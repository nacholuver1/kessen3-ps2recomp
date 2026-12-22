#include "iop_emulator.h"
#include "ps2x/iop/iop_host_spu2.h"
#include "imports/iop_cdvd.h"
#include "imports/iop_dmacman.h"
#include "core/iop_cpu.h"
#include "imports/iop_heaplib.h"
#include "imports/iop_imports.h"
#include "imports/iop_intrman.h"
#include "imports/iop_ioman.h"
#include "core/iop_kernel.h"
#include "imports/iop_loadcore.h"
#include "core/iop_memory.h"
#include "services/iop_module_loader.h"
#include "services/iop_rpc.h"
#include "imports/iop_stdio.h"
#include "imports/iop_sysclib.h"
#include "imports/iop_sysmem.h"
#include "imports/iop_timrman.h"
#include "imports/iop_vblank.h"
#include "iop_emulator_const.h"

#include <algorithm>
#include <vector>
#include <iomanip>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <functional>
#include <cctype>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <utility>
#include <cstdio>
#include <string>

// Diagnostics (Kessen II, 2026-11-29): guest calls (interrupt handlers, callbacks, RPC handlers) whose
// instruction budget ran out before they returned, so they were cut off mid-way. Read from another
// host thread by ps2xIopCallsCut().
static std::atomic<uint64_t> g_iopCallsCut{0};
static std::atomic<uint32_t> g_iopLastCutAddress{0};
static std::atomic<uint32_t> g_iopLastCutPc{0};

std::string ps2xIopCallsCut()
{
    char text[96];
    std::snprintf(text, sizeof(text), "%llu last=0x%X@pc0x%X",
                  static_cast<unsigned long long>(g_iopCallsCut.load(std::memory_order_relaxed)),
                  g_iopLastCutAddress.load(std::memory_order_relaxed), g_iopLastCutPc.load(std::memory_order_relaxed));
    return text;
}

// Speed diagnostics (Kessen II, 2026-11-29; PS2X_PERF_LOG=1): the IOP runs inline on the EE thread, so
// its interpreter's host time comes out of the game's. Totals since start, read from another host
// thread by ps2xIopPerfCounters(): host nanoseconds inside runCycles (outermost call), IOP cycles
// advanced, instructions interpreted, runCycles calls. The per-5-second line with the busy threads
// and imports is printed from the IOP's own thread (Impl::perfReport).
static std::atomic<uint64_t> g_iopPerfHostNs{0};
static std::atomic<uint64_t> g_iopPerfCycles{0};
static std::atomic<uint64_t> g_iopPerfInstructions{0};
static std::atomic<uint64_t> g_iopPerfCalls{0};

// Poll-loop fast-forward (see Impl::pollLoopAtImport): loops confirmed idle, skips made and IOP cycles
// skipped, since start. Declared where it is used (tests, diagnostics).
static std::atomic<uint64_t> g_iopPollConfirmations{0};
static std::atomic<uint64_t> g_iopPollSkips{0};
static std::atomic<uint64_t> g_iopPollSkippedCycles{0};

void ps2xIopPollSkipCounters(uint64_t out[3]) noexcept
{
    out[0] = g_iopPollConfirmations.load(std::memory_order_relaxed);
    out[1] = g_iopPollSkips.load(std::memory_order_relaxed);
    out[2] = g_iopPollSkippedCycles.load(std::memory_order_relaxed);
}

void ps2xIopPerfCounters(uint64_t out[4]) noexcept
{
    out[0] = g_iopPerfHostNs.load(std::memory_order_relaxed);
    out[1] = g_iopPerfCycles.load(std::memory_order_relaxed);
    out[2] = g_iopPerfInstructions.load(std::memory_order_relaxed);
    out[3] = g_iopPerfCalls.load(std::memory_order_relaxed);
}

namespace ps2x::iop::detail
{
    extern std::atomic<uint64_t> g_dbgRingFlagSets, g_dbgRingFlagClears, g_dbgRingFlagWaits;

    namespace
    {
        const bool g_iopPerfLog = std::getenv("PS2X_PERF_LOG") != nullptr;
        // PS2X_IOP_POLL_SKIP=0 turns the poll-loop fast-forward off (every instruction is interpreted).
        const bool g_iopPollSkip = []
        {
            const char *v = std::getenv("PS2X_IOP_POLL_SKIP");
            return !(v != nullptr && v[0] == '0');
        }();
        // Payback (Kessen II 2026-12-10; PS2X_IOP_PAYBACK=0 turns it off): IOP time that handlers run beyond
        // what the EE has granted (interrupts, callbacks, RPC bodies, slice overshoot) is taken back from later
        // grants. The SPU2 runs on IOP time, so without it the sound chip runs about 1% fast and starves movie audio.
        // Time the EE is blocked for (outside-thread waits, the wait before an RPC, module loads) is not owed.
        // At most 1/50 of a grant is taken: more than the drift (0.95%), less than the host ring can correct (5%).
        const bool g_iopPayback = []
        {
            const char *v = std::getenv("PS2X_IOP_PAYBACK");
            return !(v != nullptr && v[0] == '0');
        }();
        // Imports allowed inside a loop pass that may be skipped: more of them than this before the pass
        // returns to its anchor, and the anchor moves to the current call.
        constexpr uint32_t kPollLoopMaxImports = 16u;
        constexpr uint32_t kRamSize = IopMemory::RamSize;
        constexpr uint32_t kKernelHeapBase = IopMemory::HeapBase;
        constexpr uint32_t kKernelHeapLimit = IopMemory::HeapLimit;
        constexpr uint32_t kCallStackBase = kKernelHeapLimit;
        constexpr uint32_t kCallStackLimit = 0x001FFF00u;
        constexpr uint32_t kCallStackSize = 0x2000u;
        constexpr uint32_t kCallStackCapacity = (kCallStackLimit - kCallStackBase) / kCallStackSize;
        constexpr uint64_t kCdvdCompletionCycles = 128u;
        constexpr uint64_t kSifDmaCompletionCycles = 128u;

        uint32_t physicalAddress(uint32_t address)
        {
            return IopMemory::physicalAddress(address);
        }

        int32_t sign16(uint32_t value)
        {
            return static_cast<int16_t>(value & 0xFFFFu);
        }

        bool iequals(std::string_view lhs, std::string_view rhs)
        {
            if (lhs.size() != rhs.size())
                return false;
            for (size_t i = 0; i < lhs.size(); ++i)
            {
                if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
                    std::tolower(static_cast<unsigned char>(rhs[i])))
                    return false;
            }
            return true;
        }

    }

    class IopEmulator::Impl final : public IopGuestExecutor
    {
    public:
        using CpuState = IopCpuState;

        struct Module
        {
            int id = 0;
            std::string path;
            std::string name;
            uint32_t base = 0;
            uint32_t size = 0;
            uint32_t entry = 0;
            uint32_t gp = 0;
            bool resident = false;
            bool reserved = false;
        };

        struct GuestCallback
        {
            uint32_t function = 0;
            uint32_t gp = 0;
        };

        struct ScheduledGuestCallback
        {
            uint32_t function = 0u;
            uint32_t gp = 0u;
            uint32_t argument = 0u;
        };

        explicit Impl(IopHost &hostRef)
            : host(hostRef),
              sysmem(host, memory),
              kernel(memory),
              cdvd(host, memory, kernel),
              vblank(kernel),
              rpc(host, memory, kernel),
              sysclib(memory),
              stdio(host, memory),
              heaplib(memory),
              intrman(memory),
              dmacman(memory),
              timrman(),
              ioman(memory),
              cpuCore(memory),
              imports(memory),
              loadcore(memory, imports)
        {
            memory.setHostSpu2Clock(&hostSpu2Epoch, &totalCycles);
            reset();
        }

        void reset()
        {
            memory.reset();
            attachMemoryCard();
            kernel.reset();
            modules.clear();
            imports.reset();
            rpc.reset();
            cdvd.reset();
            intrman.reset();
            timrman.reset();
            ioman.reset();
            pendingDmaInterrupts.clear();
            earliestDmaInterrupt = UINT64_MAX;
            pendingGuestCallbacks.clear();
            resetPollLoop();
            pollThread = nullptr;
            nextModuleId = 1;
            hostSpu2Epoch += totalCycles; // the host SPU2's clock keeps counting across IOP resets
            totalCycles = 0;
            grantedCycles = 0;
            paybackCarry = 0;
            spu2Cycle = 0;
            spu2Output.clear();
            if (iopHasHostSpu2() && iopHostSpu2().reset)
                iopHostSpu2().reset(iopHostSpu2().user, hostSpu2Epoch);
            totalInstructions = 0;
            eeCycleCarry = 0;
            activeCpu = nullptr;
            lastError.clear();
            servicingDmaInterrupts = false;
            servicingGuestCallbacks = false;
            callDepth = 0u;
            secrMcCommandHandler = {};
            secrMcDevIdHandler = {};
            checkKelfPathCallback = {};
        }

        uint8_t read8(uint32_t address) const
        {
            return memory.read8(address);
        }

        uint16_t read16(uint32_t address) const
        {
            return memory.read16(address);
        }

        uint32_t read32(uint32_t address) const
        {
            return memory.read32(address);
        }

        void write8(uint32_t address, uint8_t value)
        {
            memory.write8(address, value);
            schedulePendingDma();
        }

        void write16(uint32_t address, uint16_t value)
        {
            memory.write16(address, value);
            schedulePendingDma();
        }

        void write32(uint32_t address, uint32_t value)
        {
            memory.write32(address, value);
            schedulePendingDma();
        }

        void attachMemoryCard()
        {
            // Slot 1 is a raw card image next to the folder the HLE memory card services use.
            const std::string root = host.hostPath(HostPathKind::MemoryCardRoot);
            if (root.empty())
                return;
            (void)memory.attachMemoryCard(0, root + ".ps2");
        }

        void schedulePendingDma()
        {
            if (!memory.hasDmaStart())
                return;
            while (const auto dma = memory.takeDmaStart())
            {
                pendingDmaInterrupts[dma->irq] = totalCycles + dma->delayCycles;
                earliestDmaInterrupt = std::min(earliestDmaInterrupt, totalCycles + dma->delayCycles);
            }
        }

        bool readRam(uint32_t address, void *destination, size_t size) const
        {
            return memory.readRam(address, destination, size);
        }

        bool writeRam(uint32_t address, const void *source, size_t size)
        {
            return memory.writeRam(address, source, size);
        }

        bool zeroRam(uint32_t address, size_t size)
        {
            return memory.zeroRam(address, size);
        }

        bool isHardwareAddress(uint32_t phys) const
        {
            return memory.isHardwareAddress(phys);
        }

        uint32_t allocate(uint32_t size, uint32_t alignment = 16u, std::optional<uint32_t> fixed = std::nullopt)
        {
            return memory.allocate(size, alignment, fixed);
        }

        bool freeAllocation(uint32_t address)
        {
            return memory.freeAllocation(address);
        }

        void log(LogLevel level, std::string_view text)
        {
            host.log(level, text);
        }

        bool checkInterrupt(CpuState &cpu)
        {
            if (!interruptDeliverable(cpu))
                return false;
            cpu.cop0[13] |= 0x400u;
            cpuCore.raiseException(cpu, 0u, cpu.pc, false);
            return true;
        }

        // The one test for "an interrupt would be taken now": checkInterrupt takes it, and the poll-loop
        // skip refuses to jump while it holds.
        [[nodiscard]] bool interruptDeliverable(const CpuState &cpu) const
        {
            const uint32_t status = cpu.cop0[12];
            return (status & 1u) != 0u && (status & 0x2u) == 0u && memory.interruptControl() != 0u &&
                   (memory.interruptStatus() & memory.interruptMask()) != 0u;
        }

        [[nodiscard]] static bool sameCpuState(const CpuState &a, const CpuState &b) noexcept
        {
            return a.gpr == b.gpr && a.hi == b.hi && a.lo == b.lo && a.pc == b.pc && a.cop0 == b.cop0 &&
                   a.pendingLoad == b.pendingLoad &&
                   (!a.pendingLoad || (a.pendingLoadReg == b.pendingLoadReg && a.pendingLoadValue == b.pendingLoadValue)) &&
                   a.branchPending == b.branchPending && (!a.branchPending || a.branchTarget == b.branchTarget);
        }

        void resetPollLoop() noexcept
        {
            if (pollLoop.threadId == 0 && !pollLoop.confirmed)
                return;
            memory.setWriteJournal(nullptr);
            pollLoop.threadId = 0;
            pollLoop.passes = 0;
            pollLoop.confirmed = false;
            pollLoop.journal.clear();
            pollLoop.previousJournal.clear();
        }

        void startPollPass(int threadId, const CpuState &cpu)
        {
            PollLoop &p = pollLoop;
            p.threadId = threadId;
            p.anchorStub = cpu.pc;
            p.anchorRa = cpu.gpr[31];
            p.anchorSp = cpu.gpr[29];
            p.passes = 0;
            p.importsInPass = 0;
            p.cpu = cpu;
            kernel.stateSnapshot(p.kernelState);
            p.nonRamEpoch = memory.nonRamAccessEpoch();
            p.outsideEpoch = pollOutsideEpoch;
            p.confirmed = false;
            p.journal.clear();
            p.previousJournal.clear();
            memory.setWriteJournal(&p.journal);
        }

        // Called for every import a thread is about to make (before it is dispatched). Returns true when
        // the thread's loop has just been proven to change nothing: the caller ends the slice here, with
        // the thread still at the import, and runCyclesBody skips ahead from then on.
        [[nodiscard]] bool pollLoopAtImport(const IopImportCall &call, const CpuState &cpu)
        {
            PollLoop &p = pollLoop;
            const bool pure = call.library == "thevent" &&
                              (call.ordinal == 6u || call.ordinal == 8u || call.ordinal == 11u || call.ordinal == 13u);
            if (!pure)
            {
                resetPollLoop();
                return false;
            }
            const int id = pollThread->id;
            if (p.confirmed || p.threadId != id || p.outsideEpoch != pollOutsideEpoch)
            {
                startPollPass(id, cpu);
                return false;
            }
            if (cpu.pc != p.anchorStub || cpu.gpr[31] != p.anchorRa || cpu.gpr[29] != p.anchorSp)
            {
                if (++p.importsInPass > kPollLoopMaxImports)
                    startPollPass(id, cpu);
                return false;
            }
            // Back at the anchor: one pass done.
            kernel.stateSnapshot(pollKernelScratch);
            if (!sameCpuState(cpu, p.cpu) || pollKernelScratch != p.kernelState ||
                memory.nonRamAccessEpoch() != p.nonRamEpoch || memory.writeJournalOverflowed())
            {
                startPollPass(id, cpu);
                return false;
            }
            if (p.passes >= 1u && p.journal == p.previousJournal)
            {
                p.confirmed = true;
                p.ramWriteEpoch = memory.ramWriteEpoch();
                memory.setWriteJournal(nullptr);
                g_iopPollConfirmations.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            ++p.passes;
            p.importsInPass = 0;
            p.previousJournal.swap(p.journal);
            p.journal.clear();
            return false;
        }

        // Whether the confirmed loop of `thread` would still find everything as it left it.
        [[nodiscard]] bool pollLoopStillIdle(const IopThread &thread)
        {
            const PollLoop &p = pollLoop;
            if (thread.id != p.threadId || memory.ramWriteEpoch() != p.ramWriteEpoch ||
                pollOutsideEpoch != p.outsideEpoch || !sameCpuState(thread.cpu, p.cpu) ||
                interruptDeliverable(thread.cpu))
                return false;
            kernel.stateSnapshot(pollKernelScratch);
            return pollKernelScratch == p.kernelState;
        }

        // With nothing to run: the next cycle at which something can happen (a delayed thread, a DMA
        // interrupt, a queued callback, a timer, the SPU2's next block or event), at most `target`.
        [[nodiscard]] uint64_t nextIdleWake(uint64_t target)
        {
            uint64_t nextWake = kernel.nextWakeCycle(target);
            for (const auto &[irq, completionCycle] : pendingDmaInterrupts)
                nextWake = std::min(nextWake, completionCycle);
            if (!pendingGuestCallbacks.empty())
                nextWake = std::min(nextWake, pendingGuestCallbacks.begin()->first);
            nextWake = timrman.nextEventCycle(nextWake);
            // AutoDMA completions fall on SPU2 block boundaries; sleeping past them starves streams.
            if (iopHasHostSpu2())
            {
                // The host SPU2 mixes in IOP time and raises IRQs as voices play: do not
                // skip far past it.
                const IopHostSpu2 &hostSpu2 = iopHostSpu2();
                nextWake = std::min(nextWake, totalCycles + std::max<uint64_t>(hostSpu2.maxIdleStep, 1u));
                if (hostSpu2.nextEvent)
                {
                    const uint64_t event = hostSpu2.nextEvent(hostSpu2.user);
                    if (event != UINT64_MAX)
                        nextWake = std::min(nextWake, event > hostSpu2Epoch ? event - hostSpu2Epoch : totalCycles + 1u);
                }
            }
            else
                nextWake = std::min(nextWake, spu2Cycle + static_cast<uint64_t>(memory.spu2FramesUntilBlock()) * IopSpu2::kCyclesPerSample);
            return std::min(target, nextWake);
        }

        enum class ImportDisposition
        {
            Handled,
            JumpToGuest,
            Missing,
        };

        ImportDisposition dispatchImport(const IopImportCall &call, CpuState &cpu)
        {
            if (g_iopPerfLog)
                ++perfImports[{call.library, call.ordinal}];
            const uint32_t a0 = cpu.gpr[4];
            auto setV0 = [&](uint32_t value)
            {
                cpu.gpr[2] = value;
            };

            // Diagnostic: PS2X_IOP_TRACE_IMPORTS=lo-hi (hex guest PCs) logs every import called from
            // that range, e.g. one IRX module's code (PS2X_IOP_TRACE_LIMIT lines, default 100000).
            {
                static const auto range = []()
                {
                    std::pair<uint32_t, uint32_t> r{1u, 0u};
                    if (const char *v = std::getenv("PS2X_IOP_TRACE_IMPORTS"))
                    {
                        char *end = nullptr;
                        r.first = static_cast<uint32_t>(std::strtoul(v, &end, 16));
                        if (end && *end == '-')
                            r.second = static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 16));
                    }
                    return r;
                }();
                static const uint64_t limit = []()
                {
                    const char *v = std::getenv("PS2X_IOP_TRACE_LIMIT");
                    return v ? std::strtoull(v, nullptr, 10) : 100000ull;
                }();
                static const uint64_t from = []()
                {
                    const char *v = std::getenv("PS2X_IOP_TRACE_FROM"); // IOP cycle to start at
                    return v ? std::strtoull(v, nullptr, 10) : 0ull;
                }();
                static uint64_t traced = 0u;
                static const std::string onlyLib = []()
                {
                    const char *v = std::getenv("PS2X_IOP_TRACE_LIB"); // only this import library
                    return std::string(v ? v : "");
                }();
                // PS2X_IOP_TRACE_MS=a-b[,c-d]: IOP-millisecond windows (extra to _FROM); outside every window nothing is traced.
                static const std::vector<std::pair<double, double>> windows = []()
                {
                    std::vector<std::pair<double, double>> w;
                    if (const char *v = std::getenv("PS2X_IOP_TRACE_MS"))
                    {
                        const char *p = v;
                        while (*p)
                        {
                            char *e1 = nullptr;
                            const double a = std::strtod(p, &e1);
                            if (!e1 || *e1 != '-')
                                break;
                            char *e2 = nullptr;
                            const double b = std::strtod(e1 + 1, &e2);
                            w.emplace_back(a, b);
                            if (!e2 || *e2 != ',')
                                break;
                            p = e2 + 1;
                        }
                    }
                    return w;
                }();
                bool inWindow = windows.empty();
                if (!inWindow)
                {
                    const double ms = static_cast<double>(totalCycles) * 1000.0 / kIopClockHz;
                    for (const auto &win : windows)
                        inWindow = inWindow || (ms >= win.first && ms < win.second);
                }
                // PS2X_IOP_TRACE_SKIP_ORD=n: do not trace this import ordinal (polling spam such as libsd#6).
                static const int skipOrd = []()
                {
                    const char *v = std::getenv("PS2X_IOP_TRACE_SKIP_ORD");
                    return v ? std::atoi(v) : -1;
                }();
                if (skipOrd >= 0 && static_cast<int>(call.ordinal) == skipOrd)
                    inWindow = false;
                if (inWindow && cpu.gpr[31] >= range.first && cpu.gpr[31] <= range.second && totalCycles >= from && traced < limit &&
                    (onlyLib.empty() || iequals(call.library, onlyLib)))
                {
                    ++traced;
                    std::cerr << "[iop:import] ms=" << static_cast<double>(totalCycles) * 1000.0 / kIopClockHz << " " << call.library << "#" << call.ordinal << " ra=0x" << std::hex
                              << cpu.gpr[31] << " a0=0x" << cpu.gpr[4] << " a1=0x" << cpu.gpr[5] << " a2=0x"
                              << cpu.gpr[6] << " a3=0x" << cpu.gpr[7] << std::dec << " thread="
                              << (kernel.inThread() ? 1 : 0) << " cyc=" << totalCycles << std::endl;
                }
            }

            if (iequals(call.library, "sysmem") && sysmem.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            if (iequals(call.library, "cdvdman") && cdvd.dispatchImport(call.ordinal, cpu))
            {
                if (const auto callback = cdvd.takeCompletionCallback())
                {
                    pendingGuestCallbacks.emplace(
                        totalCycles + kCdvdCompletionCycles,
                        ScheduledGuestCallback{
                            callback->address,
                            callback->gp,
                            callback->reason,
                        });
                }
                return ImportDisposition::Handled;
            }

            if (iequals(call.library, "loadcore") && loadcore.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            if (!kernel.inThread() && callDepth > 0u)
                waitOutsideThread(call.library, call.ordinal, cpu);

            if (iequals(call.library, "thbase") || iequals(call.library, "threadman"))
            {
                return kernel.dispatchThreadImport(call.ordinal, cpu, totalCycles)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "thsemap"))
            {
                return kernel.dispatchSemaphoreImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "thevent"))
            {
                return kernel.dispatchEventImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "sifcmd"))
            {
                return rpc.dispatchSifCmdImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "intrman") && intrman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (iequals(call.library, "secrman"))
            {
                switch (call.ordinal)
                {
                case 4: // SecrSetMcCommandHandler
                    secrMcCommandHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                case 5: // SecrSetMcDevIDHandler
                    secrMcDevIdHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                case 6: // SecrAuthCard(port, slot, cnum)
                    // Without the ROM's MagicGate keys the handshake cannot be replayed; the emulated
                    // card is genuine by construction, so report it authenticated as the BIOS would.
                    setV0(1);
                    return ImportDisposition::Handled;
                case 7: // SecrResetAuthCard
                    setV0(0);
                    return ImportDisposition::Handled;
                default:
                    break;
                }
            }
            if (iequals(call.library, "modload") && call.ordinal == 13u)
            {
                checkKelfPathCallback = {a0, cpu.gpr[28]};
                setV0(0);
                return ImportDisposition::Handled;
            }
            if (iequals(call.library, "ioman") && ioman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (iequals(call.library, "sifman") && call.ordinal == 32u)
            {
                // sceSifSetDmaIntr(transfers, count, callback, argument): the copy is sceSifSetDma's,
                // and completion runs the callback as the SIF0 DMA interrupt would.
                const uint32_t callback = cpu.gpr[6];
                const uint32_t argument = cpu.gpr[7];
                (void)rpc.dispatchSifManImport(7u, cpu);
                if (cpu.gpr[2] != 0u && callback != 0u)
                {
                    pendingGuestCallbacks.emplace(totalCycles + kSifDmaCompletionCycles,
                                                  ScheduledGuestCallback{callback, cpu.gpr[28], argument});
                }
                return ImportDisposition::Handled;
            }
            if (iequals(call.library, "sifman"))
            {
                return rpc.dispatchSifManImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "vblank") && vblank.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (iequals(call.library, "timrman") && timrman.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (iequals(call.library, "dmacman") && dmacman.dispatchImport(call.ordinal, cpu))
            {
                // A started channel (SIO2, SPU) queues its completion here, before the caller resumes.
                schedulePendingDma();
                return ImportDisposition::Handled;
            }
            if (iequals(call.library, "stdio") && stdio.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;
            if (iequals(call.library, "sysclib"))
            {
                return sysclib.dispatchImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (iequals(call.library, "heaplib") && heaplib.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            const uint32_t target = imports.resolve(call.library, call.ordinal, call.version);
            if (target != 0u)
            {
                cpu.pc = target;
                cpu.branchPending = false;
                return ImportDisposition::JumpToGuest;
            }

            std::ostringstream out;
            out << "[IOP] unhandled import " << call.library << ':' << call.ordinal
                << " version=0x" << std::hex << call.version << " pc=0x" << cpu.pc;
            log(LogLevel::Warning, out.str());
            setV0(0);
            return ImportDisposition::Missing;
        }

        bool step(CpuState &cpu)
        {
            if (cpu.stopped)
                return false;
            if (cpu.pc == kThreadReturnSentinel || cpu.pc == kCallReturnSentinel)
            {
                cpu.stopped = true;
                return false;
            }
            if (physicalAddress(cpu.pc) >= kRamSize)
            {
                std::ostringstream out;
                out << "[IOP] execution outside RAM pc=0x" << std::hex << cpu.pc;
                log(LogLevel::Error, out.str());
                cpu.stopped = true;
                return false;
            }
            if (checkInterrupt(cpu))
            {
                ++pollOutsideEpoch;
                return true;
            }

            // Import stubs are 'jr ra' followed by the ordinal; skip the registry for every other instruction.
            constexpr uint32_t kJrRa = 0x03E00008u;
            if (memory.read32(cpu.pc) == kJrRa)
            {
                if (const auto import = imports.decode(cpu.pc))
                {
                    // A thread's poll loop proven idle: stop the slice at this import (not yet made).
                    if (g_iopPollSkip && pollThread != nullptr && &cpu == &pollThread->cpu && pollLoopAtImport(*import, cpu))
                        return false;
                    const ImportDisposition disposition = dispatchImport(*import, cpu);
                    ++totalInstructions;
                    ++totalCycles;
                    if (outsideWaitReady != nullptr && &cpu == outsideWaitThreadCpu && !outsideWaitWoke &&
                        (*outsideWaitReady)())
                    {
                        // The thread just woke the waiting handler: the handler outranks it, so it runs now.
                        outsideWaitWoke = true;
                        cpu.yielded = true;
                    }
                    if (disposition == ImportDisposition::JumpToGuest)
                        return true;
                    cpu.pc = cpu.gpr[31];
                    cpu.branchPending = false;
                    return !cpu.stopped;
                }
            }

            const bool running = cpuCore.executeInstruction(cpu);
            schedulePendingDma();
            ++totalInstructions;
            ++totalCycles;
            return running;
        }

        uint32_t runCpu(CpuState &cpu, uint32_t instructionBudget)
        {
            CpuState *previous = activeCpu;
            activeCpu = &cpu;
            const uint64_t start = totalInstructions;
            while (!cpu.stopped && !cpu.yielded && totalInstructions - start < instructionBudget)
            {
                if (!step(cpu))
                    break;
                if (!servicingDmaInterrupts && totalCycles >= earliestDmaInterrupt)
                    servicePendingDmaInterrupts();
                if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                    servicePendingGuestCallbacks();
            }
            activeCpu = previous;
            return static_cast<uint32_t>(totalInstructions - start);
        }

        uint32_t callFunction(uint32_t address,
                              uint32_t a0,
                              uint32_t a1,
                              uint32_t a2,
                              uint32_t a3,
                              uint32_t gp,
                              uint32_t budget = kMaxCallInstructions)
        {
            struct CallDepthGuard
            {
                uint32_t &depth;
                ~CallDepthGuard() { --depth; }
            };

            const uint32_t depth = callDepth++;
            const CallDepthGuard depthGuard{callDepth};
            ++pollOutsideEpoch;
            CpuState cpu{};
            cpu.pc = address;
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            cpu.gpr[6] = a2;
            cpu.gpr[7] = a3;
            cpu.gpr[28] = gp;
            if (depth < kCallStackCapacity)
            {
                const uint32_t stackTop = kCallStackLimit - depth * kCallStackSize;
                cpu.gpr[29] = stackTop - 32u;
            }
            else if (activeCpu && activeCpu->gpr[29] > kCallStackBase + kStackGuardBytes)
            {
                // Extremely deep re-entrancy borrows unused space below the
                // suspended caller's live frame. Stack growth remains away
                // from the caller, so its saved registers stay intact.
                cpu.gpr[29] = (activeCpu->gpr[29] - kStackGuardBytes) & ~15u;
            }
            else
            {
                cpu.gpr[29] = kCallStackBase - 32u;
            }
            cpu.gpr[31] = kCallReturnSentinel;
            const uint32_t ranOutside = runCpu(cpu, budget);
            if (g_iopPerfLog && depth == 0u)
                perfOutsideInstructions += ranOutside;
            if (cpu.pc != kCallReturnSentinel)
            {
                // The budget ran out before the function returned: it was cut off mid-way.
                g_iopCallsCut.fetch_add(1, std::memory_order_relaxed);
                g_iopLastCutAddress.store(address, std::memory_order_relaxed);
                g_iopLastCutPc.store(cpu.pc, std::memory_order_relaxed);
            }
            return cpu.gpr[2];
        }

        uint32_t executeGuestFunction(uint32_t address,
                                      uint32_t a0,
                                      uint32_t a1,
                                      uint32_t a2,
                                      uint32_t a3,
                                      uint32_t gp) override
        {
            return callFunction(address, a0, a1, a2, a3, gp);
        }

        uint32_t executeGuestFunctionWithBudget(uint32_t address,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t a2,
                                                uint32_t a3,
                                                uint32_t gp,
                                                uint32_t instructionBudget) override
        {
            return callFunction(address, a0, a1, a2, a3, gp, instructionBudget);
        }

        // Not that good to use exception handling for control flow but will do for now
        void servicePendingDmaInterrupts()
        {
            if (servicingDmaInterrupts || pendingDmaInterrupts.empty())
                return;

            servicingDmaInterrupts = true;

            std::vector<int> completed;
            earliestDmaInterrupt = UINT64_MAX;
            for (auto it = pendingDmaInterrupts.begin(); it != pendingDmaInterrupts.end();)
            {
                if (it->second > totalCycles)
                {
                    earliestDmaInterrupt = std::min(earliestDmaInterrupt, it->second);
                    ++it;
                    continue;
                }
                completed.push_back(it->first);
                it = pendingDmaInterrupts.erase(it);
            }
            try
            {
                for (const int irq : completed)
                    (void)intrman.dispatchInterrupt(irq, *this);
            }
            catch (...)
            {
                servicingDmaInterrupts = false;
                throw;
            }
            servicingDmaInterrupts = false;
        }

        void servicePendingGuestCallbacks()
        {
            if (servicingGuestCallbacks || pendingGuestCallbacks.empty())
                return;

            std::vector<ScheduledGuestCallback> callbacks;
            for (auto it = pendingGuestCallbacks.begin(); it != pendingGuestCallbacks.end();)
            {
                if (it->first > totalCycles)
                    break;
                callbacks.push_back(it->second);
                it = pendingGuestCallbacks.erase(it);
            }
            if (callbacks.empty())
                return;

            servicingGuestCallbacks = true;
            try
            {
                for (const ScheduledGuestCallback &callback : callbacks)
                {
                    if (callback.function != 0u)
                    {
                        (void)callFunction(callback.function,
                                           callback.argument,
                                           0u,
                                           0u,
                                           0u,
                                           callback.gp,
                                           100000u);
                    }
                }
            }
            catch (...)
            {
                servicingGuestCallbacks = false;
                throw;
            }
            servicingGuestCallbacks = false;
        }

        void runCycles(uint64_t cycles) noexcept
        {
            if (!g_iopPerfLog)
            {
                runCyclesBody(cycles);
                return;
            }
            const bool outermost = perfDepth++ == 0u;
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t cyclesBefore = totalCycles;
            const uint64_t instructionsBefore = totalInstructions;
            runCyclesBody(cycles);
            --perfDepth;
            if (!outermost)
                return;
            const auto t1 = std::chrono::steady_clock::now();
            g_iopPerfHostNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()),
                                      std::memory_order_relaxed);
            g_iopPerfCycles.fetch_add(totalCycles - cyclesBefore, std::memory_order_relaxed);
            g_iopPerfInstructions.fetch_add(totalInstructions - instructionsBefore, std::memory_order_relaxed);
            g_iopPerfCalls.fetch_add(1u, std::memory_order_relaxed);
            if (t1 - perfLastReport >= std::chrono::seconds(5))
                perfReport(t1);
        }

        // One line per 5 s of host time: how much of the EE thread the IOP interpreter took, how much of
        // the IOP's time a thread was running (busy) against idle time skipped, and who ran.
        void perfReport(std::chrono::steady_clock::time_point now) noexcept
        {
            try
            {
                const double seconds = std::chrono::duration<double>(now - perfLastReport).count();
                const uint64_t hostNs = g_iopPerfHostNs.load(std::memory_order_relaxed);
                const uint64_t calls = g_iopPerfCalls.load(std::memory_order_relaxed);
                const uint64_t cycles = totalCycles - perfLastCycles;
                const uint64_t instructions = totalInstructions - perfLastInstructions;
                std::ostringstream out;
                out << "[perf:iop] host_share=" << std::fixed << std::setprecision(1)
                    << 100.0 * static_cast<double>(hostNs - perfLastHostNs) / (seconds * 1e9) << "% iop_mhz="
                    << std::setprecision(2) << static_cast<double>(cycles) / seconds / 1e6 << " instr_mips="
                    << static_cast<double>(instructions) / seconds / 1e6 << " busy=" << std::setprecision(1)
                    << (cycles ? 100.0 * static_cast<double>(instructions) / static_cast<double>(cycles) : 0.0)
                    << "% calls/s=" << std::setprecision(0) << static_cast<double>(calls - perfLastCalls) / seconds
                    << " outside_instr=" << perfOutsideInstructions;
                const double msPerCycle = 1000.0 / static_cast<double>(kIopClockHz);
                out << " ahead_ms=" << std::setprecision(1)
                    << static_cast<double>(static_cast<int64_t>(totalCycles - grantedCycles)) * msPerCycle
                    << " excused_ms=" << static_cast<double>(excusedCycles) * msPerCycle
                    << " payback=" << (g_iopPayback ? "on" : "off")
                    << " repaid_ms=" << static_cast<double>(repaidCycles) * msPerCycle
                    << " forgiven_ms=" << static_cast<double>(forgivenCycles) * msPerCycle << std::setprecision(0);
                {
                    const uint64_t skips = g_iopPollSkips.load(std::memory_order_relaxed);
                    const uint64_t skipped = g_iopPollSkippedCycles.load(std::memory_order_relaxed);
                    out << " poll_skip=" << (g_iopPollSkip ? "on" : "off") << " skips/s=" << static_cast<double>(skips - pollLastSkips) / seconds
                        << " skipped=" << std::setprecision(1)
                        << (cycles ? 100.0 * static_cast<double>(skipped - pollLastSkippedCycles) / static_cast<double>(cycles) : 0.0)
                        << "% confirmed=" << g_iopPollConfirmations.load(std::memory_order_relaxed);
                    pollLastSkips = skips;
                    pollLastSkippedCycles = skipped;
                }
                std::vector<std::pair<uint64_t, int>> order;
                for (const auto &[id, t] : perfThreads)
                    order.emplace_back(t.instructions, id);
                std::sort(order.rbegin(), order.rend());
                for (size_t i = 0; i < order.size() && i < 4u; ++i)
                {
                    const PerfThread &t = perfThreads[order[i].second];
                    out << " | thread " << std::dec << order[i].second << " entry=0x" << std::hex << t.entry << std::dec
                        << " instr=" << t.instructions << " slices=" << t.slices << " pcs";
                    std::vector<std::pair<uint64_t, uint32_t>> pages;
                    for (const auto &[page, n] : t.pcPages)
                        pages.emplace_back(n, page);
                    std::sort(pages.rbegin(), pages.rend());
                    for (size_t k = 0; k < pages.size() && k < 4u; ++k)
                        out << " 0x" << std::hex << (pages[k].second << 6) << std::dec << "x" << pages[k].first;
                }
                std::vector<std::pair<uint64_t, std::pair<std::string, uint16_t>>> calledMost;
                for (const auto &[key, n] : perfImports)
                    calledMost.emplace_back(n, key);
                std::sort(calledMost.rbegin(), calledMost.rend());
                out << " | imports";
                for (size_t i = 0; i < calledMost.size() && i < 8u; ++i)
                    out << " " << calledMost[i].second.first << ":" << calledMost[i].second.second << "x" << calledMost[i].first;
                std::cerr << out.str() << std::endl;
                perfLastReport = now;
                perfLastCycles = totalCycles;
                perfLastInstructions = totalInstructions;
                perfLastHostNs = hostNs;
                perfLastCalls = calls;
                perfOutsideInstructions = 0u;
                perfThreads.clear();
                perfImports.clear();
            }
            catch (...)
            {
            }
        }

        void runCyclesBody(uint64_t cycles) noexcept
        {
            try
            {
                const uint64_t target = totalCycles + cycles;
                // PS2X_IOP_DESCRIBE_EVERY=N: print the IOP kernel state (threads, semaphores, event
                // flags, timers) every N seconds of IOP time, from the IOP's own thread.
                static const uint64_t describeEvery = []
                {
                    const char *v = std::getenv("PS2X_IOP_DESCRIBE_EVERY");
                    return v != nullptr ? std::strtoull(v, nullptr, 10) * static_cast<uint64_t>(kIopClockHz) : 0ull;
                }();
                if (describeEvery != 0u && totalCycles >= nextDescribeCycle)
                {
                    nextDescribeCycle = totalCycles + describeEvery;
                    std::cerr << "[iop:describe] cycle=" << totalCycles << kernel.describe() << std::endl;
                }
                while (totalCycles < target)
                {
                    advanceSpu2();
                    servicePendingDmaInterrupts();
                    servicePendingGuestCallbacks();
                    timrman.serviceDue(totalCycles, *this);
                    IopThread *next = kernel.beginNextReady(totalCycles);
                    if (!next)
                    {
                        totalCycles = std::max(totalCycles + 1u, nextIdleWake(target));
                        continue;
                    }
                    if (pollLoop.confirmed)
                    {
                        // Only the watched thread, and only while it is the one the scheduler picked: a
                        // higher-priority thread that became ready runs, and the proof is void.
                        if (next->id == pollLoop.threadId && pollLoopStillIdle(*next))
                        {
                            // The running thread's loop changes nothing: let IOP time pass without it.
                            const uint64_t skipFrom = totalCycles;
                            totalCycles = std::max(totalCycles + 1u, nextIdleWake(target));
                            g_iopPollSkips.fetch_add(1u, std::memory_order_relaxed);
                            g_iopPollSkippedCycles.fetch_add(totalCycles - skipFrom, std::memory_order_relaxed);
                            kernel.endTimeslice(*next, kThreadReturnSentinel);
                            continue;
                        }
                        resetPollLoop();
                    }
                    else if (pollLoop.threadId != 0 && next->id != pollLoop.threadId)
                        resetPollLoop(); // another thread runs: the watched pass is void
                    const uint64_t before = totalCycles;
                    // Restored on every way out of the slice, a throw included: a stale pointer would
                    // outlive the thread it names.
                    struct SliceGuard
                    {
                        CpuState *&threadCpu;
                        CpuState *const previousThreadCpu;
                        IopThread *&thread;
                        IopThread *const previousThread;
                        ~SliceGuard()
                        {
                            threadCpu = previousThreadCpu;
                            thread = previousThread;
                        }
                    };
                    uint32_t ran = 0u;
                    {
                        const SliceGuard sliceGuard{outsideWaitThreadCpu, outsideWaitThreadCpu, pollThread, pollThread};
                        outsideWaitThreadCpu = &next->cpu;
                        pollThread = next;
                        ran = runCpu(next->cpu, static_cast<uint32_t>(std::min<uint64_t>(kDefaultSlice, target - totalCycles)));
                    }
                    if (g_iopPerfLog)
                    {
                        PerfThread &perf = perfThreads[next->id];
                        perf.instructions += ran;
                        ++perf.slices;
                        perf.entry = next->entry;
                        ++perf.pcPages[next->cpu.pc >> 6];
                    }
                    kernel.endTimeslice(*next, kThreadReturnSentinel);
                    if (totalCycles == before)
                        ++totalCycles;
                    if (outsideWaitWoke && outsideWaitReady != nullptr)
                        break;
                }
            }
            catch (...)
            {
                // Runtime scheduling must never throw through EeScheduler::accountCycles().
            }
        }

        // RPC handlers run synchronously, outside any IOP thread, so a blocking wait cannot park them. The
        // real server thread would sleep while the rest of the IOP keeps running, so do exactly that here:
        // run other threads, timers and interrupts until the wait can be satisfied.
        void waitOutsideThread(std::string_view library, uint16_t ordinal, const CpuState &cpu)
        {
            constexpr uint64_t kSliceCycles = 2048u;
            constexpr uint64_t kGiveUpCycles = kIopClockHz; // a second of IOP time; then fall back to not blocking
            std::function<bool()> ready;
            uint64_t wakeCycle = 0u;
            if (iequals(library, "thevent") && ordinal == 10u) // WaitEventFlag
                ready = [&, id = static_cast<int>(cpu.gpr[4]), bits = cpu.gpr[5], mode = cpu.gpr[6]]()
                { return kernel.eventFlagReady(id, bits, mode); };
            else if (iequals(library, "thsemap") && ordinal == 8u) // WaitSema
                ready = [&, id = static_cast<int>(cpu.gpr[4])]()
                { return kernel.semaphoreReady(id); };
            else if ((iequals(library, "thbase") || iequals(library, "threadman")) && ordinal == 33u) // DelayThread
            {
                wakeCycle = totalCycles + (static_cast<uint64_t>(cpu.gpr[4]) * kIopClockHz + 999'999ull) / 1'000'000ull;
                ready = [&]()
                { return totalCycles >= wakeCycle; };
            }
            else
                return;

            // The waiting handler's instruction budget must not be spent by the code that runs meanwhile.
            const uint64_t instructionsBefore = totalInstructions;
            const uint64_t started = totalCycles;
            const uint64_t giveUp = totalCycles + kGiveUpCycles;
            // Diagnostic: waits that nest, run long (every 250 ms of IOP time) or give up are reported
            // (rate-limited), so a stall inside an RPC handler shows which wait it is, and the first
            // three give-ups list every IOP thread, event flag, semaphore and timer. A handler that
            // keeps giving up usually waits for an interrupt that never comes; look at what should
            // raise it (Kessen II: the sound driver's stream refill waited for an SPU2 IRQ while its
            // voices looped on damaged stream data).
            static thread_local uint32_t s_depth = 0u;
            static std::atomic<uint32_t> s_reports{0u};
            const uint32_t depth = ++s_depth;
            const uint32_t waitId = cpu.gpr[4];
            auto report = [&](const char *what)
            {
                const uint32_t n = s_reports.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (n <= 64u || (n % 256u) == 0u)
                    std::cerr << "[iop:wait] #" << n << " " << what << " " << library << "#" << ordinal << " id=" << waitId
                              << " a1=0x" << std::hex << cpu.gpr[5] << " a2=0x" << cpu.gpr[6] << " pc=0x" << cpu.pc << std::dec
                              << " depth=" << depth << " elapsed_us=" << (totalCycles - started) * 1'000'000ull / kIopClockHz
                              << " ready=" << (ready() ? 1 : 0) << std::endl;
            };
            if (depth > 1u)
                report("nested");
            uint64_t nextNote = started + kIopClockHz / 4u;
            // PS2X_IOP_WAKE_PREEMPT=0 restores the old behaviour (re-check only between 2048-cycle slices,
            // letting the waking thread run on past its wake-up call).
            static const bool wakePreempt = []()
            {
                const char *v = std::getenv("PS2X_IOP_WAKE_PREEMPT");
                return v == nullptr || v[0] != '0';
            }();
            const std::function<bool()> *const previousReady = outsideWaitReady;
            const bool previousWoke = outsideWaitWoke;
            if (wakePreempt)
            {
                outsideWaitReady = &ready;
                outsideWaitWoke = false;
            }
            struct RestoreWait
            {
                const std::function<bool()> *&slot;
                const std::function<bool()> *value;
                bool &woke;
                bool wokeValue;
                ~RestoreWait()
                {
                    slot = value;
                    woke = wokeValue;
                }
            } restoreWait{outsideWaitReady, previousReady, outsideWaitWoke, previousWoke};
            const ExcuseWait excuse{*this, library, ordinal};
            while (!ready() && totalCycles < giveUp)
            {
                runCycles(wakeCycle != 0u ? std::min(kSliceCycles, std::max<uint64_t>(wakeCycle - totalCycles, 1u)) : kSliceCycles);
                if (wakeCycle == 0u && totalCycles >= nextNote)
                {
                    // PS2X_IOP_RING=<hex IOP address of the sound driver's ring struct>: used (+56), state (+68), flag-4 set/clear counts.
                    static const uint32_t ringAddr = []()
                    {
                        const char *v = std::getenv("PS2X_IOP_RING");
                        return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : 0u;
                    }();
                    if (ringAddr != 0u)
                        std::fprintf(stderr, "[iop:ring] iop_ms=%.1f used=0x%x state=%u sets=%llu clears=%llu servDma=%d servCb=%d pendCb=%zu\n",
                                     static_cast<double>(totalCycles) * 1000.0 / kIopClockHz, memory.read32(ringAddr + 56u),
                                     memory.read32(ringAddr + 68u),
                                     static_cast<unsigned long long>(g_dbgRingFlagSets.load()), static_cast<unsigned long long>(g_dbgRingFlagClears.load()),
                                     servicingDmaInterrupts ? 1 : 0, servicingGuestCallbacks ? 1 : 0, pendingGuestCallbacks.size());
                    report("still waiting");
                    nextNote += kIopClockHz / 4u;
                }
            }
            if (!ready())
            {
                report("gave up");
                static std::atomic<uint32_t> s_dumps{0u};
                if (s_dumps.fetch_add(1u, std::memory_order_relaxed) < 3u)
                {
                    std::cerr << "[iop:wait] state at give-up:" << kernel.describe() << std::endl;
                    std::cerr << "[iop:wait] timers at give-up: " << timrman.describe(totalCycles) << std::endl;
                    // Diagnostic: PS2X_IOP_RAM_DUMP=<file> writes the 2 MB of IOP RAM at the first give-up (game data: local reading only).
                    if (s_dumps.load(std::memory_order_relaxed) == 1u)
                        if (const char *dumpPath = std::getenv("PS2X_IOP_RAM_DUMP"); dumpPath && *dumpPath)
                            if (std::FILE *f = std::fopen(dumpPath, "wb"))
                            {
                                std::fwrite(memory.ram().data(), 1, IopMemory::RamSize, f);
                                std::fclose(f);
                            }
                }
            }
            --s_depth;
            totalInstructions = instructionsBefore;
        }

        // The handler stands in for the server's own thread, which only gets the CPU once every ready
        // thread that outranks it has blocked. Running it at once lets a stop request tear down objects
        // a more urgent thread is still iterating (CRI's PSM thread then calls through a freed vtable).
        RpcResult handleRpc(const RpcRequest &request)
        {
            const int priority = rpc.serverPriority(request.sid);
            // The request arrives as a SIF interrupt, so a thread stopped inside CpuSuspendIntr also keeps the
            // server out until it re-enables interrupts, whatever its priority.
            const auto mustWait = [&]()
            { return kernel.hasCriticalSectionInProgress() || (priority >= 0 && kernel.hasReadyAtOrAbove(priority)); };
            constexpr uint64_t kSliceCycles = 2048u;
            const uint64_t giveUp = totalCycles + kIopClockHz; // a busy-looping thread must not hang the EE
            {
                lastRpcSid = request.sid;
                lastRpcFunction = request.function;
                if (request.sid == 0x4b534e48u)
                {
                    static const uint32_t ringAddr2 = []()
                    {
                        const char *v = std::getenv("PS2X_IOP_RING");
                        return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : 0u;
                    }();
                    static std::atomic<uint32_t> s_ringLines{0u};
                    if (ringAddr2 != 0u && s_ringLines.fetch_add(1u, std::memory_order_relaxed) < 600u)
                        std::fprintf(stderr, "[iop:ringrpc] iop_ms=%.1f fn=%u used=0x%x state=%u sets=%llu clears=%llu phase=%u open=%u\n",
                                     static_cast<double>(totalCycles) * 1000.0 / kIopClockHz, request.function,
                                     memory.read32(ringAddr2 + 56u), memory.read32(ringAddr2 + 68u),
                                     static_cast<unsigned long long>(g_dbgRingFlagSets.load()),
                                     static_cast<unsigned long long>(g_dbgRingFlagClears.load()),
                                     static_cast<unsigned>(memory.read8(ringAddr2 + 0x73u)), static_cast<unsigned>(memory.read8(ringAddr2 + 0x72u)));
                }
                const ExcuseWait excuse{*this, "rpc-prewait"};
                while (mustWait() && totalCycles < giveUp)
                    runCycles(kSliceCycles);
            }
            return rpc.handleRpc(request, *this);
        }

        void advanceSpu2()
        {
            if (iopHasHostSpu2())
            {
                constexpr size_t kHostFlushFrames = 512u;
                memory.advanceHostSpu2(spu2Output);
                if (spu2Output.size() >= kHostFlushFrames * 2u)
                {
                    host.audioOutput(spu2Output.data(), spu2Output.size() / 2u);
                    spu2Output.clear();
                }
                return;
            }
            constexpr size_t kFlushFrames = 512u;
            while (totalCycles - spu2Cycle >= IopSpu2::kCyclesPerSample)
            {
                const uint64_t due = (totalCycles - spu2Cycle) / IopSpu2::kCyclesPerSample;
                // Stop at each AutoDMA block so a completion IRQ can restart the stream before the next pull.
                const uint32_t frames = static_cast<uint32_t>(std::min<uint64_t>(due, memory.spu2FramesUntilBlock()));
                memory.mixSpu2(frames, spu2Output);
                spu2Cycle += static_cast<uint64_t>(frames) * IopSpu2::kCyclesPerSample;
                schedulePendingDma();
                servicePendingDmaInterrupts();
                if (spu2Output.size() >= kFlushFrames * 2u)
                {
                    host.audioOutput(spu2Output.data(), spu2Output.size() / 2u);
                    spu2Output.clear();
                }
            }
        }

        // Disc modules are loaded from anonymous buffers; their export table names what they are.
        std::string exportedLibraryName(const Module &module) const
        {
            constexpr uint32_t kExportMagic = 0x41C00000u;
            for (uint32_t address = module.base; address + 20u <= module.base + module.size; address += 4u)
            {
                if (memory.read32(address) != kExportMagic)
                    continue;
                std::string name;
                for (uint32_t i = 0; i < 8u; ++i)
                {
                    const char c = static_cast<char>(memory.read8(address + 12u + i));
                    if (c == '\0')
                        break;
                    name.push_back(c);
                }
                return name;
            }
            return {};
        }

        ModuleLoadResult loadImage(std::string path, std::span<const uint8_t> image, const void *arguments, uint32_t argumentSize)
        {
            ModuleLoadResult result{true, -1, -1};
            const IopImageLoadResult loaded = IopModuleLoader::load(image, memory);
            if (!loaded)
            {
                if (loaded.error == IopImageLoadError::InvalidElf)
                    log(LogLevel::Error, "[IOP] rejected invalid/non-MIPS IRX ELF");
                else if (loaded.error == IopImageLoadError::ArenaExhausted)
                    log(LogLevel::Error, "[IOP] module arena exhausted");
                return result;
            }
            if (!loaded.relocationsComplete)
                log(LogLevel::Warning, "[IOP] one or more IRX relocations were unsupported");
            imports.forgetDecodedStubs();

            Module module;
            module.id = nextModuleId++;
            module.path = std::move(path);
            const size_t slash = module.path.find_last_of("/\\:");
            module.name = slash == std::string::npos ? module.path : module.path.substr(slash + 1u);
            module.base = loaded.base;
            module.size = loaded.size;
            module.entry = loaded.entry;
            module.gp = loaded.gp;
            module.reserved = loaded.reserved;

            // Module entries take (argc, argv); drivers such as CRI ADX read their configuration
            // ("spucore=1", thread priorities) from argv and silently fall back to defaults otherwise.
            const std::span<const uint8_t> rawArguments(static_cast<const uint8_t *>(arguments),
                                                        arguments ? argumentSize : 0u);
            uint32_t argc = 0u;
            const size_t argvBytes = IopModuleLoader::buildStartArguments(module.name, rawArguments, 0u, argc).size();
            uint32_t args = allocate(static_cast<uint32_t>(argvBytes), 16u);
            if (args)
            {
                const std::vector<uint8_t> argv = IopModuleLoader::buildStartArguments(module.name, rawArguments, args, argc);
                writeRam(args, argv.data(), argv.size());
            }
            else
            {
                argc = 0u;
            }
            const uint32_t startResult = callFunction(module.entry, argc, args, 0u, 0u, module.gp);
            if (args)
                freeAllocation(args);
            module.resident = startResult == 0u || startResult == 2u;
            result.moduleId = module.id;
            result.startResult = static_cast<int32_t>(startResult);
            modules[module.id] = std::move(module);

            std::ostringstream out;
            out << "[IOP] loaded IRX id=" << result.moduleId
                << " entry=0x" << std::hex << modules[result.moduleId].entry
                << " base=0x" << modules[result.moduleId].base
                << " start=" << std::dec << result.startResult;
            if (const std::string library = exportedLibraryName(modules[result.moduleId]); !library.empty())
                out << " exports=" << library;
            if (argc > 1u)
            {
                out << " args=\"";
                for (const uint8_t c : rawArguments)
                    out << (c == 0u ? ' ' : static_cast<char>(c));
                out << '"';
            }
            log(LogLevel::Info, out.str());
            return result;
        }

        ModuleLoadResult loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
        {
            const ExcuseWait excuse{*this, "load"};
            std::vector<uint8_t> image;
            if (!IopModuleLoader::readWholeHostFile(host, path, image))
            {
                log(LogLevel::Warning, std::string("[IOP] failed to open IRX '") + std::string(path) + "'");
                return {true, -1, -1};
            }
            return loadImage(std::string(path), image, arguments, argumentSize);
        }

        ModuleLoadResult loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
        {
            const ExcuseWait excuse{*this, "load-buffer"};
            std::vector<uint8_t> image;
            // sceSifLoadModuleBuffer takes an IOP address the EE filled with sceSifSetDma;
            // EE memory remains a fallback for hosts that stage the image there.
            if (!IopModuleLoader::readElfFromIopRam(memory, guestAddress, image) &&
                !IopModuleLoader::readElfFromGuest(host, guestAddress, image))
            {
                std::ostringstream out;
                out << "[IOP] no ELF image at buffer 0x" << std::hex << guestAddress << " in IOP or EE memory";
                log(LogLevel::Warning, out.str());
                return {true, -1, -1};
            }
            std::ostringstream tag;
            tag << "buffer@0x" << std::hex << guestAddress;
            return loadImage(tag.str(), image, arguments, argumentSize);
        }

        bool stopModule(int32_t moduleId, int32_t *result)
        {
            auto it = modules.find(moduleId);
            if (it == modules.end())
                return false;
            // A removable IRX normally exposes a stop entry through module metadata. We do not guess it; terminate owned execution and release the image cleanly.
            kernel.terminateThreadsInRange(it->second.base, it->second.size);
            rpc.removeServersInRange(it->second.base, it->second.size);
            imports.eraseRange(it->second.base, it->second.size);
            if (it->second.reserved)
                (void)memory.freeAllocation(it->second.base);
            modules.erase(it);
            kernel.cleanupDeadThreads();
            if (result)
                *result = 0;
            return true;
        }

        IopHost &host;
        IopMemory memory;
        IopSysmem sysmem;
        IopKernel kernel;
        IopCdvd cdvd;
        IopVblank vblank;
        IopRpcBridge rpc;
        IopSysclib sysclib;
        IopStdio stdio;
        IopHeaplib heaplib;
        IopIntrman intrman;
        IopDmacman dmacman;
        IopTimrman timrman;
        IopIoman ioman;
        IopCpuCore cpuCore;
        IopImportRegistry imports;
        IopLoadcore loadcore;
        std::map<int, Module> modules;
        std::map<int, uint64_t> pendingDmaInterrupts;
        // Never later than the earliest entry above, so the per-instruction check can skip the map walk.
        uint64_t earliestDmaInterrupt = UINT64_MAX;
        std::multimap<uint64_t, ScheduledGuestCallback> pendingGuestCallbacks;
        uint32_t nextModuleId = 1;
        uint64_t totalCycles = 0;
        uint64_t spu2Cycle = 0;
        uint64_t nextDescribeCycle = 0;
        uint64_t hostSpu2Epoch = 0; // cycles of the runs before the last IOP reset (host SPU2 clock)
        std::vector<int16_t> spu2Output;
        uint64_t totalInstructions = 0;
        uint64_t eeCycleCarry = 0;
        // Cycles runEeCycles has been asked for; totalCycles - grantedCycles is what the IOP is ahead by. The rest
        // are totals for the [perf:iop] line: waits and loads not owed, cycles repaid, and lead dropped by the clamp.
        uint64_t grantedCycles = 0;
        uint64_t excusedCycles = 0;
        uint64_t paybackCarry = 0;
        uint64_t repaidCycles = 0;
        uint64_t forgivenCycles = 0;
        bool excusing = false; // inside an ExcuseWait: nested ones add nothing
        uint32_t lastRpcSid = 0u; // the latest RPC, for the long-wait line
        uint32_t lastRpcFunction = 0u;

        uint64_t grantTarget = 0; // where the running grant ends in totalCycles (0 outside runEeCycles)

        // Around time the EE is blocked for: what it runs past the running grant is not owed. A wait that fits
        // inside a grant has used that grant's own time, so it excuses nothing.
        struct ExcuseWait
        {
            Impl &iop;
            const uint64_t from;
            const bool outer;
            const std::string_view what; // for the long-wait line
            const uint32_t detail;
            ExcuseWait(Impl &impl, std::string_view label, uint32_t number = 0u) noexcept
                : iop(impl), from(impl.totalCycles), outer(!impl.excusing), what(label), detail(number)
            {
                iop.excusing = true;
            }
            ~ExcuseWait()
            {
                if (!outer)
                    return;
                iop.excusing = false;
                if (g_iopPerfLog && iop.totalCycles > from + kIopClockHz / 20u) // over 50 ms of IOP time
                    std::fprintf(stderr, "[iop:longwait] ms=%.1f %.*s %u rpc_sid=0x%x rpc_fn=%u\n",
                                 static_cast<double>(iop.totalCycles - from) * 1000.0 / kIopClockHz,
                                 static_cast<int>(what.size()), what.data(), detail, iop.lastRpcSid, iop.lastRpcFunction);
                const uint64_t owedFrom = std::max(from, iop.grantTarget);
                if (iop.totalCycles > owedFrom)
                {
                    const uint64_t added = iop.totalCycles - owedFrom;
                    iop.excusedCycles += added;
                    iop.grantedCycles += added;
                }
            }
        };
        // Poll-loop fast-forward. The IOP is interpreted inline on the EE's host thread, and a guest
        // thread that polls without ever blocking (a stream reader checking its ring buffer: harmless on
        // hardware, where the IOP is its own CPU) makes the interpreter run every IOP cycle: 36.9 million
        // instructions a second, most of a host core, taken from the game. When such a loop is proven to
        // change nothing, the scheduler treats the thread like the idle path does (IOP time jumps to the
        // next wake) until something it could observe changes. The thread stays the running one, so
        // lower-priority threads still do not run, as on hardware.
        //
        // Proof (pollLoopAtImport), all required. A pass runs from one import call site (the anchor:
        // stub, return address, stack pointer) back to the same site.
        //  - Every import called in the pass depends only on kernel state (set / clear / poll / refer
        //    event flag). Any other import ends the attempt: time, disc, I/O, waits and delays.
        //  - No access outside plain RAM during the pass (hardware registers, SPU2, SIO2, scratchpad).
        //  - No other guest code ran: no other thread's slice, no interrupt, no handler or callback.
        //  - At the anchor the CPU state and the kernel state equal those of the previous visit,
        //    for two passes in a row, and both passes wrote the same values to the same RAM addresses.
        //    The second pass then started from the state the first one left and reproduced it, so every
        //    further pass is the same: a fixed point.
        // While skipping (pollLoopStillIdle), before every jump: no RAM write since (by anyone: handlers,
        // other threads, host-side copies from the EE or the disc), kernel state and CPU state
        // unchanged, no other guest code ran, no interrupt deliverable. Otherwise the thread runs for
        // real again, and detection starts over.
        struct PollLoop
        {
            int threadId = 0; // thread being watched; 0 = none
            uint32_t anchorStub = 0;
            uint32_t anchorRa = 0;
            uint32_t anchorSp = 0;
            uint32_t passes = 0; // complete passes that left CPU and kernel state unchanged
            uint32_t importsInPass = 0;
            CpuState cpu;
            std::vector<uint64_t> kernelState; // IopKernel::stateSnapshot at the anchor
            uint64_t nonRamEpoch = 0;
            uint64_t outsideEpoch = 0;
            std::vector<IopMemory::WriteRecord> journal;
            std::vector<IopMemory::WriteRecord> previousJournal;
            bool confirmed = false;
            uint64_t ramWriteEpoch = 0; // at confirmation
        };
        PollLoop pollLoop;
        IopThread *pollThread = nullptr; // the thread whose slice is running (runCyclesBody)
        std::vector<uint64_t> pollKernelScratch;
        uint64_t pollOutsideEpoch = 0;   // guest code that ran outside the watched thread's own passes
        uint64_t pollLastSkips = 0;      // PS2X_PERF_LOG deltas
        uint64_t pollLastSkippedCycles = 0;
        // PS2X_PERF_LOG: what the interpreter spent its instructions on since the last line.
        struct PerfThread
        {
            uint64_t instructions = 0;
            uint64_t slices = 0;
            uint32_t entry = 0;
            std::map<uint32_t, uint64_t> pcPages; // pc >> 6 at each slice end -> slices
        };
        uint32_t perfDepth = 0;
        std::chrono::steady_clock::time_point perfLastReport = std::chrono::steady_clock::now();
        uint64_t perfLastCycles = 0;
        uint64_t perfLastInstructions = 0;
        uint64_t perfLastHostNs = 0;
        uint64_t perfLastCalls = 0;
        uint64_t perfOutsideInstructions = 0; // interrupt handlers, callbacks, RPC handlers (callFunction)
        std::map<int, PerfThread> perfThreads;
        std::map<std::pair<std::string, uint16_t>, uint64_t> perfImports;
        CpuState *activeCpu = nullptr;
        // An RPC handler waiting outside any thread (waitOutsideThread): its wait condition, and the CPU of
        // the IOP thread now running inside that wait. When the running thread makes the condition true
        // (SetEventFlag, SignalSema, ...), it is stopped right after that call and the handler resumes at
        // once, as the server's own thread would preempt it on hardware.
        const std::function<bool()> *outsideWaitReady = nullptr;
        CpuState *outsideWaitThreadCpu = nullptr;
        bool outsideWaitWoke = false;
        std::string lastError;
        bool servicingDmaInterrupts = false;
        bool servicingGuestCallbacks = false;
        uint32_t callDepth = 0u;
        GuestCallback secrMcCommandHandler;
        GuestCallback secrMcDevIdHandler;
        GuestCallback checkKelfPathCallback;
    };

    IopEmulator::IopEmulator(IopHost &host)
        : m_impl(std::make_unique<Impl>(host))
    {
    }

    IopEmulator::~IopEmulator() = default;

    void IopEmulator::reset()
    {
        m_impl->reset();
    }

    ModuleLoadResult IopEmulator::loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
    {
        return m_impl->loadModule(path, arguments, argumentSize);
    }

    ModuleLoadResult IopEmulator::loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
    {
        return m_impl->loadModuleBuffer(guestAddress, arguments, argumentSize);
    }

    bool IopEmulator::stopModule(int32_t moduleId, int32_t *result)
    {
        return m_impl->stopModule(moduleId, result);
    }

    int32_t IopEmulator::findModuleByAddress(uint32_t address) const noexcept
    {
        const uint32_t phys = address & 0x1FFFFFFFu;
        for (const auto &[id, module] : m_impl->modules)
        {
            if (phys >= module.base && phys - module.base < module.size)
                return id;
        }
        return -1;
    }

    void IopEmulator::runEeCycles(uint64_t eeCycles) noexcept
    {
        const uint64_t total = m_impl->eeCycleCarry + eeCycles;
        uint64_t iopCycles = total / 8u;
        m_impl->eeCycleCarry = total % 8u;
        m_impl->grantedCycles += iopCycles;
        if (g_iopPayback && m_impl->totalCycles + iopCycles > m_impl->grantedCycles)
        {
            uint64_t ahead = m_impl->totalCycles + iopCycles - m_impl->grantedCycles;
            constexpr uint64_t kMaxAhead = kIopClockHz / 4u; // a longer lead is dropped, not repaid
            if (ahead > kMaxAhead)
            {
                m_impl->forgivenCycles += ahead - kMaxAhead;
                m_impl->grantedCycles += ahead - kMaxAhead;
                ahead = kMaxAhead;
            }
            m_impl->paybackCarry += iopCycles; // keeps grants under 50 cycles paying too
            const uint64_t pay = std::min(ahead, m_impl->paybackCarry / 50u);
            m_impl->paybackCarry %= 50u;
            m_impl->repaidCycles += pay;
            iopCycles -= pay;
        }
        if (iopCycles)
        {
            m_impl->grantTarget = m_impl->totalCycles + iopCycles;
            m_impl->runCycles(iopCycles);
            m_impl->grantTarget = 0u;
        }
    }

    RpcResult IopEmulator::handleRpc(const RpcRequest &request)
    {
        return m_impl->handleRpc(request);
    }

    bool IopEmulator::hasRpcServer(uint32_t sid) const noexcept
    {
        return m_impl->rpc.hasServer(sid);
    }

    void IopEmulator::onSifTransfer(const SifTransfer &transfer)
    {
        m_impl->rpc.onSifTransfer(transfer);
    }

    uint32_t IopEmulator::allocateMemory(uint32_t size, uint32_t alignment)
    {
        return m_impl->memory.allocate(size, alignment);
    }

    bool IopEmulator::freeMemory(uint32_t address)
    {
        return m_impl->memory.freeAllocation(address);
    }

    bool IopEmulator::readMemory(uint32_t address, void *destination, size_t size) const
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.readRam(address, destination, size);
    }

    bool IopEmulator::writeMemory(uint32_t address, const void *source, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.writeRam(address, source, size);
    }

    bool IopEmulator::zeroMemory(uint32_t address, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.zeroRam(address, size);
    }

    bool IopEmulator::isMemoryRange(uint32_t address, size_t size) const
    {
        const bool physicalSegment = address < IopMemory::RamSize;
        const bool cachedSegment = address >= 0x80000000u && address < 0x80200000u;
        const bool uncachedSegment = address >= 0xA0000000u && address < 0xA0200000u;
        if (!physicalSegment && !cachedSegment && !uncachedSegment)
            return false;
        const uint32_t physical = IopMemory::physicalAddress(address);
        return physical <= IopMemory::RamSize && size <= IopMemory::RamSize - physical;
    }

    uint64_t IopEmulator::cycles() const noexcept
    {
        return m_impl->totalCycles;
    }

    uint64_t IopEmulator::instructions() const noexcept
    {
        return m_impl->totalInstructions;
    }

    uint32_t IopEmulator::loadedModuleCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->modules.size());
    }

    uint32_t IopEmulator::threadCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->kernel.threadCount());
    }

    uint32_t IopEmulator::rpcServerCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->rpc.serverCount());
    }

}
