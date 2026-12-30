#include "MiniTest.h"
#include "ps2_runtime.h"
#include "ps2_syscalls.h"
#include "runtime/ee_scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// EeScheduler.cpp (Kessen II, 2026-11-29): the VBlank host-time base rule; declared where it is used.
std::chrono::steady_clock::time_point ps2xVBlankHostBase(std::chrono::steady_clock::time_point missed,
                                                         std::chrono::steady_clock::time_point now,
                                                         uint32_t backlogPeriods, bool *dropped) noexcept;

using namespace ps2_syscalls;

namespace
{
    constexpr int KE_OK = 0;
    constexpr int KE_EVF_COND = -421;

    constexpr uint32_t WEF_OR = 1u;
    constexpr uint32_t WEF_CLEAR = 0x10u;
    constexpr uint32_t WEF_CLEAR_ALL = 0x20u;

    struct Ps2EventFlagInfo
    {
        uint32_t attr;
        uint32_t option;
        uint32_t initBits;
        uint32_t currBits;
        int32_t numThreads;
        int32_t reserved1;
        int32_t reserved2;
    };

    static_assert(sizeof(Ps2EventFlagInfo) == 28u, "Unexpected Ps2EventFlagInfo layout.");

    struct TestEnv
    {
        std::vector<uint8_t> rdram;
        PS2Runtime runtime;

        TestEnv() : rdram(PS2_RAM_SIZE, 0u)
        {
        }
    };

    std::atomic<uint32_t> g_lastIntcArg{0u};
    constexpr uint32_t kIdleVSyncWaitPc = 0x00160000u;
    constexpr uint32_t kVSyncWaitPc = 0x00160100u;
    constexpr uint32_t kVSyncResumePc = 0x00160110u;
    constexpr uint32_t kIrqWaitPc = 0x00160200u;
    constexpr uint32_t kIrqResumePc = 0x00160210u;
    constexpr uint32_t kIntcHandlerPc = 0x00160220u;
    constexpr uint32_t kIrqStackWaitPc = 0x00160230u;
    constexpr uint32_t kIrqStackResumePc = 0x00160240u;
    constexpr uint32_t kIrqStackHandlerPc = 0x00160250u;
    constexpr uint32_t kIrqRegistrationSp = 0x001E0000u;
    constexpr uint32_t kIrqRegistrationGuardAddr = kIrqRegistrationSp - 16u;
    constexpr uint32_t kISemaWaitPc = 0x00160300u;
    constexpr uint32_t kISemaResumePc = 0x00160310u;
    constexpr uint32_t kISemaDriverPc = 0x00160320u;
    constexpr uint32_t kISemaHandlerPc = 0x00160330u;
    constexpr uint32_t kEventWaitPc = 0x00160400u;
    constexpr uint32_t kEventResumePc = 0x00160410u;
    constexpr uint32_t kEventProducerPc = 0x00160420u;
    constexpr uint32_t kTimer2WaitPc = 0x00160500u;
    constexpr uint32_t kTimer2ResumePc = 0x00160510u;
    constexpr uint32_t kTimer2HandlerPc = 0x00160520u;
    constexpr uint32_t kInvocationQueuePc = 0x00160530u;
    constexpr uint32_t kInvocationQueueResumePc = 0x00160540u;
    constexpr uint32_t kInvocationQueueHandlerPc = 0x00160550u;
    constexpr uint32_t kSequenceMainPc = 0x00160560u;
    constexpr uint32_t kSequenceResumePc = 0x00160570u;
    constexpr uint32_t kSequenceMemberPc = 0x00160580u;
    constexpr uint32_t kSequenceCount = 48u;
    constexpr uint32_t kSequencePresetSp = 0x001D0000u;

    constexpr uint32_t kTimer2Count = 0x10001000u;
    constexpr uint32_t kTimer2Mode = 0x10001010u;
    constexpr uint32_t kTimer2Compare = 0x10001020u;
    constexpr uint32_t kTimerModeBusClockDiv256 = 2u;
    constexpr uint32_t kTimerModeCue = 1u << 7u;
    constexpr uint32_t kTimerModeCmpe = 1u << 8u;
    constexpr uint32_t kTimerModeEquf = 1u << 10u;

    constexpr uint32_t kVSyncFlagAddr = 0x1800u;
    constexpr uint32_t kVSyncTickAddr = 0x1810u;
    constexpr uint32_t kEventResultAddr = 0x1820u;

    std::vector<int> g_dispatchTrace;
    int g_testSemaphoreId = 0;
    int g_testEventFlagId = 0;
    int32_t g_resumedResult = 0;
    uint32_t g_vsyncFlag = 0;
    uint64_t g_vsyncTick = 0;
    uint64_t g_vsyncCsr = 0;
    std::atomic<bool> g_timer2Resumed{false};
    uint32_t g_irqObservedSp = 0u;
    uint32_t g_invocationQueueRuns = 0u;
    uint32_t g_invocationQueueSp = 0u;
    bool g_invocationQueueSpChanged = false;
    std::vector<uint32_t> g_sequenceOrder;
    std::vector<uint32_t> g_sequenceSps;
    uint32_t g_sequenceExpectedSp = 0u;
    uint32_t g_sequencePresetIndex = ~0u;

    void setRegU32(R5900Context &ctx, int reg, uint32_t value)
    {
        ctx.r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(value));
    }

    int32_t getRegS32(const R5900Context &ctx, int reg)
    {
        return static_cast<int32_t>(::getRegU32(&ctx, reg));
    }

    bool callSyscall(uint32_t syscallNumber, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        return dispatchNumericSyscall(syscallNumber, rdram, ctx, runtime);
    }

    void writeGuestU32(uint8_t *rdram, uint32_t addr, uint32_t value)
    {
        std::memcpy(rdram + addr, &value, sizeof(value));
    }

    uint32_t readGuestU32(const uint8_t *rdram, uint32_t addr)
    {
        uint32_t value = 0;
        std::memcpy(&value, rdram + addr, sizeof(value));
        return value;
    }

    uint64_t readGuestU64(const uint8_t *rdram, uint32_t addr)
    {
        uint64_t value = 0;
        std::memcpy(&value, rdram + addr, sizeof(value));
        return value;
    }

    template <typename Predicate>
    bool waitUntil(Predicate pred, std::chrono::milliseconds timeout)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (pred())
            {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return pred();
    }

    void cleanupRuntime(TestEnv &env)
    {
        env.runtime.requestStop();
    }

    void idleVSyncWait(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        WaitVSyncTick(rdram, ctx, runtime, -1);
    }

    void schedulerVSyncWait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.setVSyncFlag(kVSyncFlagAddr, kVSyncTickAddr);
        ctx->pc = kVSyncResumePc;
        scheduler.waitVSync(scheduler.currentVSyncTick());
    }

    void schedulerVSyncResume(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_vsyncFlag = readGuestU32(rdram, kVSyncFlagAddr);
        g_vsyncTick = readGuestU64(rdram, kVSyncTickAddr);
        g_vsyncCsr = runtime->memory().gs().csr.load(std::memory_order_acquire);
        g_resumedResult = getRegS32(*ctx, 2);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerIntcHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        g_dispatchTrace.push_back(2);
        g_lastIntcArg.store(getRegU32(ctx, 5), std::memory_order_relaxed);
        ctx->pc = 0u;
    }

    void schedulerIrqWait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(1);
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.addIrqHandler(false, 2u, kIntcHandlerPc, true, 0xCAFEu, 0u, 0u);
        ctx->pc = kIrqResumePc;
        scheduler.waitVSync(scheduler.currentVSyncTick());
    }

    void schedulerIrqResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(3);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerIrqStackHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *)
    {
        g_irqObservedSp = getRegU32(ctx, 29);
        const uint64_t clobber = 0u;
        std::memcpy(rdram + g_irqObservedSp - sizeof(clobber), &clobber, sizeof(clobber));
        ctx->pc = 0u;
    }

    void schedulerIrqStackWait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.addIrqHandler(false,
                                2u,
                                kIrqStackHandlerPc,
                                true,
                                0u,
                                0u,
                                kIrqRegistrationSp);
        ctx->pc = kIrqStackResumePc;
        scheduler.waitVSync(scheduler.currentVSyncTick());
    }

    void schedulerIrqStackResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerISemaHandler(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(3);
        runtime->eeScheduler().signalSemaphore(g_testSemaphoreId, true);
        g_dispatchTrace.push_back(4);
        ctx->pc = 0u;
    }

    void schedulerISemaDriver(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(2);
        ctx->pc = 0u;
        runtime->eeScheduler().dispatchIrq(true, 5u);
    }

    void schedulerISemaWait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(1);
        EeScheduler &scheduler = runtime->eeScheduler();
        g_testSemaphoreId = scheduler.createSemaphore(0, 1, 0u, 0u);
        scheduler.addIrqHandler(true, 5u, kISemaHandlerPc, true, 0u, 0u, 0u);

        EeThreadCreateParams driver{};
        driver.entry = kISemaDriverPc;
        driver.stack = 0x1C000u;
        driver.stackSize = 0x1000u;
        driver.priority = 10;
        const int driverId = scheduler.createThread(driver);
        scheduler.startThread(driverId, 0u, *ctx, false);

        ctx->pc = kISemaResumePc;
        scheduler.waitSemaphore(g_testSemaphoreId);
    }

    void schedulerISemaResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(5);
        g_resumedResult = getRegS32(*ctx, 2);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerEventProducer(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(2);
        ctx->pc = 0u;
        runtime->eeScheduler().setEventFlag(g_testEventFlagId, 0x6u, false);
        runtime->eeScheduler().transferIfRequested(false);
    }

    void schedulerEventWait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(1);
        EeScheduler &scheduler = runtime->eeScheduler();
        g_testEventFlagId = scheduler.createEventFlag(0u, 0u, 0u);

        EeThreadCreateParams producer{};
        producer.entry = kEventProducerPc;
        producer.stack = 0x1D000u;
        producer.stackSize = 0x1000u;
        producer.priority = 10;
        const int producerId = scheduler.createThread(producer);
        scheduler.startThread(producerId, 0u, *ctx, false);

        ctx->pc = kEventResumePc;
        scheduler.waitEventFlag(g_testEventFlagId, 0x2u, WEF_OR | WEF_CLEAR, kEventResultAddr);
    }

    void schedulerEventResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(3);
        g_resumedResult = getRegS32(*ctx, 2);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerTimer2Handler(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(2);
        PS2Memory &memory = runtime->memory();
        memory.writeIORegister(kTimer2Mode, memory.readIORegister(kTimer2Mode) | kTimerModeEquf);
        runtime->eeScheduler().signalSemaphore(g_testSemaphoreId, true);
        ctx->pc = 0u;
    }

    void schedulerTimer2Wait(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(1);
        EeScheduler &scheduler = runtime->eeScheduler();
        g_testSemaphoreId = scheduler.createSemaphore(0, 1, 0u, 0u);
        scheduler.addIrqHandler(false, 11u, kTimer2HandlerPc, true, 0u, 0u, 0u);

        PS2Memory &memory = runtime->memory();
        memory.writeIORegister(kTimer2Count, 0u);
        memory.writeIORegister(kTimer2Compare, 8u);
        memory.writeIORegister(kTimer2Mode,
                               kTimerModeBusClockDiv256 | kTimerModeCue | kTimerModeCmpe | kTimerModeEquf);

        ctx->pc = kTimer2ResumePc;
        scheduler.waitSemaphore(g_testSemaphoreId);
    }

    void schedulerTimer2Resume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_dispatchTrace.push_back(3);
        g_resumedResult = getRegS32(*ctx, 2);
        g_timer2Resumed.store(true, std::memory_order_release);
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerInvocationQueueHandler(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        const uint32_t sp = getRegU32(ctx, 29);
        if (g_invocationQueueSp == 0u)
        {
            g_invocationQueueSp = sp;
        }
        else if (g_invocationQueueSp != sp)
        {
            g_invocationQueueSpChanged = true;
        }
        ++g_invocationQueueRuns;
        ctx->pc = 0u;
    }

    void schedulerQueueManyInvocations(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        constexpr uint32_t kInvocationCount = 96u;
        EeScheduler &scheduler = runtime->eeScheduler();
        for (uint32_t i = 0u; i < kInvocationCount; ++i)
        {
            GuestInvocation invocation{};
            invocation.kind = GuestInvocationKind::Interrupt;
            invocation.tag = i;
            invocation.context.pc = kInvocationQueueHandlerPc;
            setRegU32(invocation.context, 31, 0u);
            scheduler.queueInvocation(std::move(invocation));
        }
        ctx->pc = kInvocationQueueResumePc;
    }

    void schedulerInvocationQueueResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = 0u;
        runtime->requestStop();
    }

    void schedulerSequenceMember(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        g_sequenceOrder.push_back(getRegU32(ctx, 4));
        g_sequenceSps.push_back(getRegU32(ctx, 29));
        ctx->pc = 0u;
    }

    void schedulerSequenceMain(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        g_sequenceExpectedSp = scheduler.invocationStackTop();
        std::vector<GuestInvocation> invocations;
        for (uint32_t i = 0u; i < kSequenceCount; ++i)
        {
            GuestInvocation invocation{};
            invocation.kind = GuestInvocationKind::Interrupt;
            invocation.tag = i;
            invocation.context.pc = kSequenceMemberPc;
            setRegU32(invocation.context, 4, i);
            setRegU32(invocation.context, 29, i == g_sequencePresetIndex ? kSequencePresetSp : 0u);
            setRegU32(invocation.context, 31, 0u);
            invocations.push_back(std::move(invocation));
        }
        ctx->pc = kSequenceResumePc;
        scheduler.invokeCurrentSequence(std::move(invocations));
    }

    void schedulerSequenceResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        ctx->pc = 0u;
        runtime->requestStop();
    }

    bool runInvocationSequence(TestEnv &env, uint32_t presetIndex)
    {
        env.runtime.registerFunction(kSequenceMainPc, schedulerSequenceMain);
        env.runtime.registerFunction(kSequenceResumePc, schedulerSequenceResume);
        env.runtime.registerFunction(kSequenceMemberPc, schedulerSequenceMember);

        g_sequenceOrder.clear();
        g_sequenceSps.clear();
        g_sequenceExpectedSp = 0u;
        g_sequencePresetIndex = presetIndex;

        R5900Context mainContext{};
        mainContext.pc = kSequenceMainPc;
        env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
        try
        {
            env.runtime.eeScheduler().run();
        }
        catch (const std::runtime_error &error)
        {
            if (std::string_view(error.what()) != "EE invocation stack space exhausted")
            {
                throw;
            }
            return false;
        }
        return true;
    }

    // Invocation stacks of threads that exit or are deleted must be handed out again (Kessen2-Recomp issue 4; the
    // first three tests follow Kessen II's fork commit 1b1f84a).
    constexpr uint32_t kRecycleStartPc = 0x001605F0u;
    constexpr uint32_t kRecycleMainPc = 0x00160600u;
    constexpr uint32_t kRecycleWorkerPc = 0x00160610u;
    constexpr uint32_t kRecycleHolderPc = 0x00160620u;
    constexpr uint32_t kRecycleParentPc = 0x00160630u;
    constexpr uint32_t kRecycleDonePc = 0x00160640u;
    constexpr uint32_t kRecycleBlockPc = 0x00160650u;
    // More than the 254 thread ids (2..255), so every id is issued at least twice; the stack area has 32 slots here.
    constexpr uint32_t kRecycleRounds = 600u;

    enum class RecycleEnd
    {
        SelfDelete,   // ExitDeleteThread
        Delete,       // ExitThread, then DeleteThread
        Terminate     // blocked, then TerminateThread and DeleteThread
    };

    uint32_t g_recycleRounds = 0u;
    uint32_t g_recycleRuns = 0u;
    int g_recycleLastId = 0;
    RecycleEnd g_recycleEnd = RecycleEnd::SelfDelete;
    uint32_t g_recycleHeldSp = 0u;
    bool g_recycleHeldSpReused = false;
    int g_recycleSemaphoreId = 0;
    std::vector<int> g_recycleIdCounts;
    int g_recycleParentId = 0;
    bool g_recycleParentDeletes = false;
    bool g_recycleParentRan = false;
    uint32_t g_recycleSecondSp = 0u;

    int createRecycleThread(EeScheduler &scheduler, uint32_t entry, uint32_t stack)
    {
        EeThreadCreateParams params{};
        params.entry = entry;
        params.stack = stack;
        params.stackSize = stack != 0u ? 0x1000u : 0u;
        params.priority = 10;
        return scheduler.createThread(params);
    }

    int startRecycleThread(EeScheduler &scheduler, const R5900Context &caller, uint32_t entry, uint32_t stack)
    {
        const int id = createRecycleThread(scheduler, entry, stack);
        scheduler.startThread(id, 0u, caller, false);
        return id;
    }

    void recycleWorker(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        g_recycleHeldSpReused |= scheduler.invocationStackTop() == g_recycleHeldSp;
        ++g_recycleRuns;
        if (g_recycleEnd == RecycleEnd::Terminate)
        {
            ctx->pc = kRecycleBlockPc;
            scheduler.waitSemaphore(g_recycleSemaphoreId);
            return;
        }
        ctx->pc = 0u;
        scheduler.exitCurrent(g_recycleEnd == RecycleEnd::SelfDelete);
    }

    // Takes a stack and stays blocked, so its thread record survives.
    void recycleHolder(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        g_recycleHeldSp = scheduler.invocationStackTop();
        ctx->pc = kRecycleBlockPc;
        scheduler.waitSemaphore(g_recycleSemaphoreId);
    }

    // First run: takes a stack, starts a thread with no stack of its own (it inherits a pointer into that stack)
    // and ends. A second run under the same id must get another stack.
    void recycleParent(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        if (g_recycleParentRan)
        {
            g_recycleSecondSp = scheduler.invocationStackTop();
            ctx->pc = 0u;
            runtime->requestStop();
            return;
        }
        g_recycleParentRan = true;
        g_recycleHeldSp = scheduler.invocationStackTop();
        R5900Context caller = *ctx;
        // Somewhere inside the stack, written through the uncached alias of the same RAM.
        setRegU32(caller, 29, (g_recycleHeldSp - 0x100u) | 0x20000000u);
        EeThreadCreateParams params{};
        params.entry = kRecycleDonePc;
        params.priority = 9;
        scheduler.startThread(scheduler.createThread(params), 0u, caller, false);
        ctx->pc = 0u;
        scheduler.exitCurrent(g_recycleParentDeletes);
    }

    // The inheriting thread ends up here, blocked for good, as does any released waiter.
    void recycleDone(uint8_t *, R5900Context *, PS2Runtime *runtime)
    {
        runtime->eeScheduler().waitSemaphore(g_recycleSemaphoreId);
    }

    void recycleMain(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        if (g_recycleLastId != 0 && g_recycleEnd != RecycleEnd::SelfDelete)
        {
            uint32_t ownedStack = 0u;
            if (g_recycleEnd == RecycleEnd::Terminate)
            {
                scheduler.terminateThread(g_recycleLastId, ownedStack, false);
            }
            scheduler.deleteThread(g_recycleLastId, ownedStack);
        }
        if (g_recycleRounds++ == kRecycleRounds)
        {
            ctx->pc = 0u;
            runtime->requestStop();
            return;
        }
        g_recycleLastId = startRecycleThread(scheduler, *ctx, kRecycleWorkerPc, 0x1C000u);
        ++g_recycleIdCounts.at(static_cast<size_t>(g_recycleLastId));
    }

    // Runs after the parent has ended: brings its id back, by restarting it or by using up every other id.
    void recycleAgain(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        if (g_recycleParentDeletes)
        {
            for (int attempt = 0; attempt < 300; ++attempt)
            {
                const int id = createRecycleThread(scheduler, kRecycleParentPc, 0x1C000u);
                if (id == g_recycleParentId)
                {
                    break;
                }
                uint32_t ownedStack = 0u;
                scheduler.deleteThread(id, ownedStack);
            }
        }
        ctx->pc = kRecycleDonePc;
        scheduler.startThread(g_recycleParentId, 0u, *ctx, false);
    }

    void recycleBegin(uint8_t *, R5900Context *ctx, PS2Runtime *runtime, uint32_t firstEntry, uint32_t mainPc)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        int oldPriority = 0;
        scheduler.changePriority(EeScheduler::kMainThreadId, 50, false, oldPriority);
        g_recycleSemaphoreId = scheduler.createSemaphore(0, 1, 0u, 0u);
        ctx->pc = mainPc;
        if (firstEntry != 0u)
        {
            g_recycleParentId = startRecycleThread(scheduler, *ctx, firstEntry, 0x1D000u);
        }
    }
    void recycleStartPlain(uint8_t *r, R5900Context *c, PS2Runtime *rt) { recycleBegin(r, c, rt, 0u, kRecycleMainPc); }
    void recycleStartHolder(uint8_t *r, R5900Context *c, PS2Runtime *rt)
    {
        recycleBegin(r, c, rt, kRecycleHolderPc, kRecycleMainPc);
    }
    void recycleStartParent(uint8_t *r, R5900Context *c, PS2Runtime *rt)
    {
        recycleBegin(r, c, rt, kRecycleParentPc, kRecycleWorkerPc);
    }

    // Returns false when the run ended because the stack area ran out.
    bool runStackRecycling(TestEnv &env, PS2Runtime::RecompiledFunction first, RecycleEnd end)
    {
        env.runtime.registerFunction(kRecycleStartPc, first);
        env.runtime.registerFunction(kRecycleMainPc, recycleMain);
        env.runtime.registerFunction(kRecycleWorkerPc, first == recycleStartParent ? recycleAgain : recycleWorker);
        env.runtime.registerFunction(kRecycleHolderPc, recycleHolder);
        env.runtime.registerFunction(kRecycleParentPc, recycleParent);
        env.runtime.registerFunction(kRecycleDonePc, recycleDone);
        env.runtime.registerFunction(kRecycleBlockPc, recycleDone);

        g_recycleRounds = 0u;
        g_recycleRuns = 0u;
        g_recycleLastId = 0;
        g_recycleEnd = end;
        g_recycleHeldSp = 0u;
        g_recycleHeldSpReused = false;
        g_recycleIdCounts.assign(256u, 0);
        g_recycleParentId = 0;
        g_recycleParentRan = false;
        g_recycleSecondSp = 0u;

        R5900Context mainContext{};
        mainContext.pc = kRecycleStartPc;
        env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
        try
        {
            env.runtime.eeScheduler().run();
        }
        catch (const std::runtime_error &error)
        {
            if (std::string_view(error.what()) != "EE invocation stack space exhausted")
            {
                throw;
            }
            return false;
        }
        return true;
    }

    // Kessen II freeze fix B (docs/freeze-fix-plan.md): what the scheduler's event pass does and in what order.
    // Trace marks: 1 first guest function, 9 the function it returns to, others as noted per test.
    constexpr uint32_t kPassMainPc = 0x00161000u;
    constexpr uint32_t kPassNextPc = 0x00161010u;
    constexpr uint32_t kPassLastPc = 0x00161020u;
    constexpr uint32_t kPassIntc2Pc = 0x00161030u;
    constexpr uint32_t kPassIntc3Pc = 0x00161040u;
    constexpr uint32_t kPassAlarmPc = 0x00161050u;
    constexpr uint32_t kPassTimerPc = 0x00161060u;
    constexpr uint32_t kPassThreadPc = 0x00161070u;
    constexpr uint64_t kPassAlarmTickCycles = 18875u; // just over 64 us of EE cycles

    std::vector<int> g_passTrace;
    bool g_passCheckpointDue = false;
    uint64_t g_passVSyncTick = 0u; // VBlanks seen when the cause-3 handler ran
    std::chrono::steady_clock::time_point g_passAlarmSet{};
    std::chrono::steady_clock::duration g_passAlarmElapsed{};

    void passMark(R5900Context *ctx, int mark, uint32_t nextPc)
    {
        g_passTrace.push_back(mark);
        ctx->pc = nextPc;
    }

    void passLast(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        passMark(ctx, 9, 0u);
        runtime->requestStop();
    }
    void passIntc2(uint8_t *, R5900Context *ctx, PS2Runtime *) { passMark(ctx, 2, 0u); }
    void passIntc3(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        g_passVSyncTick = runtime->eeScheduler().currentVSyncTick();
        passMark(ctx, 3, 0u);
    }
    void passAlarm(uint8_t *, R5900Context *ctx, PS2Runtime *)
    {
        g_passAlarmElapsed = std::chrono::steady_clock::now() - g_passAlarmSet;
        passMark(ctx, static_cast<int>(getRegU32(ctx, 6)), 0u);
    }
    void passTimer(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        PS2Memory &memory = runtime->memory();
        memory.writeIORegister(kTimer2Mode, memory.readIORegister(kTimer2Mode) | kTimerModeEquf);
        passMark(ctx, 11, 0u);
    }
    void passThread(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        passMark(ctx, 4, 0u);
        runtime->eeScheduler().exitCurrent(false);
    }

    void passPostEvent(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.addIrqHandler(false, 3u, kPassIntc3Pc, true, 0u, 0u, 0u);
        std::thread([&scheduler]() { scheduler.postEvent(EeEvent{EeEventType::VBlankEnd, 0u, 0u}); }).join();
        g_passCheckpointDue = scheduler.checkpointDue(1u);
        passMark(ctx, 1, kPassLastPc);
    }

    void passEarlyDeadline(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        g_passAlarmSet = std::chrono::steady_clock::now();
        scheduler.setAlarm(500u, kPassAlarmPc, 5u, 0u, 0u); // 32 ms of host time
        scheduler.accountCycles(static_cast<uint32_t>(500u * kPassAlarmTickCycles));
        passMark(ctx, 1, kPassLastPc);
    }

    void passOrder(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.addIrqHandler(false, 2u, kPassIntc2Pc, true, 0u, 0u, 0u);
        scheduler.addIrqHandler(false, 3u, kPassIntc3Pc, true, 0u, 0u, 0u);
        scheduler.setAlarm(300u, kPassAlarmPc, 7u, 0u, 0u); // after VBlank start and end
        scheduler.setAlarm(100u, kPassAlarmPc, 5u, 0u, 0u); // before VBlank start
        scheduler.setAlarm(262u, kPassAlarmPc, 6u, 0u, 0u); // between start and end
        std::this_thread::sleep_for(std::chrono::milliseconds(40)); // everything is past on the host clock
        scheduler.accountCycles(5'900'000u);                        // 20 ms: one VBlank, three alarms
        passMark(ctx, 1, kPassLastPc);
    }

    void passNotYetDue(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        runtime->eeScheduler().setAlarm(100u, kPassAlarmPc, 5u, 0u, 0u);
        passMark(ctx, 1, kPassNextPc);
    }
    void passNowDue(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        runtime->eeScheduler().accountCycles(static_cast<uint32_t>(100u * kPassAlarmTickCycles));
        passMark(ctx, 8, kPassLastPc);
    }

    void passTimerStart(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        scheduler.addIrqHandler(false, 11u, kPassTimerPc, true, 0u, 0u, 0u);
        PS2Memory &memory = runtime->memory();
        memory.writeIORegister(kTimer2Count, 0u);
        memory.writeIORegister(kTimer2Compare, 8u);
        memory.writeIORegister(kTimer2Mode,
                               kTimerModeBusClockDiv256 | kTimerModeCue | kTimerModeCmpe | kTimerModeEquf);
        scheduler.accountCycles(100000u);
        passMark(ctx, 1, kPassLastPc);
    }

    void passStopEvent(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        std::thread([&scheduler]() { scheduler.postEvent(EeEvent{EeEventType::Stop, 0u, 0u}); }).join();
        passMark(ctx, 1, kPassLastPc);
    }

    void passPreempt(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &scheduler = runtime->eeScheduler();
        int oldPriority = 0;
        scheduler.changePriority(EeScheduler::kMainThreadId, 50, false, oldPriority);
        EeThreadCreateParams params{};
        params.entry = kPassThreadPc;
        params.stack = 0x1C000u;
        params.stackSize = 0x1000u;
        params.priority = 10;
        // No transferIfRequested: only the event pass after this function can apply the preemption.
        scheduler.startThread(scheduler.createThread(params), 0u, *ctx, false);
        passMark(ctx, 1, kPassLastPc);
    }

    std::vector<int> runEventPass(TestEnv &env, PS2Runtime::RecompiledFunction first)
    {
        env.runtime.memory().initialize();
        env.runtime.registerFunction(kPassMainPc, first);
        env.runtime.registerFunction(kPassNextPc, passNowDue);
        env.runtime.registerFunction(kPassLastPc, passLast);
        env.runtime.registerFunction(kPassIntc2Pc, passIntc2);
        env.runtime.registerFunction(kPassIntc3Pc, passIntc3);
        env.runtime.registerFunction(kPassAlarmPc, passAlarm);
        env.runtime.registerFunction(kPassTimerPc, passTimer);
        env.runtime.registerFunction(kPassThreadPc, passThread);
        g_passTrace.clear();
        g_passCheckpointDue = false;
        g_passVSyncTick = 0u;
        g_passAlarmElapsed = {};
        R5900Context mainContext{};
        mainContext.pc = kPassMainPc;
        EeScheduler &scheduler = env.runtime.eeScheduler();
        scheduler.setHostTimeCatchUp(false); // only the cycles a test accounts move guest time
        scheduler.reset(env.rdram.data(), mainContext);
        scheduler.run();
        return g_passTrace;
    }
}

void register_ps2_runtime_interrupt_tests()
{
    MiniTest::Case("PS2RuntimeInterrupt", [](TestCase &tc)
    {
        tc.Run("negative interrupt-safe EE syscall ids dispatch", [](TestCase &t)
        {
            TestEnv env;

            constexpr uint32_t kEventParamAddr = 0x1200u;
            constexpr uint32_t kStatusAddr = 0x1210u;

            const uint32_t eventParam[3] = {
                0u,
                0u,
                0u
            };
            std::memcpy(env.rdram.data() + kEventParamAddr, eventParam, sizeof(eventParam));

            R5900Context createCtx{};
            setRegU32(createCtx, 4, kEventParamAddr);
            CreateEventFlag(env.rdram.data(), &createCtx, &env.runtime);
            const int32_t eid = getRegS32(createCtx, 2);
            t.IsTrue(eid > 0, "CreateEventFlag should return a valid event id");

            R5900Context disableIntcCtx{};
            setRegU32(disableIntcCtx, 4, 2u);
            t.IsTrue(callSyscall(static_cast<uint32_t>(-0x1B), env.rdram.data(), &disableIntcCtx, &env.runtime),
                     "negative iDisableIntc syscall id should dispatch");
            t.Equals(getRegS32(disableIntcCtx, 2), KE_OK, "negative iDisableIntc should return KE_OK");

            R5900Context enableIntcCtx{};
            setRegU32(enableIntcCtx, 4, 2u);
            t.IsTrue(callSyscall(static_cast<uint32_t>(-0x1A), env.rdram.data(), &enableIntcCtx, &env.runtime),
                     "negative iEnableIntc syscall id should dispatch");
            t.Equals(getRegS32(enableIntcCtx, 2), KE_OK, "negative iEnableIntc should return KE_OK");

            R5900Context disableDmacCtx{};
            setRegU32(disableDmacCtx, 4, 5u);
            t.IsTrue(callSyscall(static_cast<uint32_t>(-0x1D), env.rdram.data(), &disableDmacCtx, &env.runtime),
                     "negative iDisableDmac syscall id should dispatch");
            t.Equals(getRegS32(disableDmacCtx, 2), KE_OK, "negative iDisableDmac should return KE_OK");

            R5900Context enableDmacCtx{};
            setRegU32(enableDmacCtx, 4, 5u);
            t.IsTrue(callSyscall(static_cast<uint32_t>(-0x1C), env.rdram.data(), &enableDmacCtx, &env.runtime),
                     "negative iEnableDmac syscall id should dispatch");
            t.Equals(getRegS32(enableDmacCtx, 2), KE_OK, "negative iEnableDmac should return KE_OK");

            R5900Context setEventFlagCtx{};
            setRegU32(setEventFlagCtx, 4, static_cast<uint32_t>(eid));
            setRegU32(setEventFlagCtx, 5, 0x6u);
            t.IsTrue(callSyscall(static_cast<uint32_t>(-0x53), env.rdram.data(), &setEventFlagCtx, &env.runtime),
                     "negative iSetEventFlag syscall id should dispatch");
            t.Equals(getRegS32(setEventFlagCtx, 2), KE_OK, "negative iSetEventFlag should return KE_OK");

            R5900Context referCtx{};
            setRegU32(referCtx, 4, static_cast<uint32_t>(eid));
            setRegU32(referCtx, 5, kStatusAddr);
            ReferEventFlagStatus(env.rdram.data(), &referCtx, &env.runtime);
            t.Equals(getRegS32(referCtx, 2), KE_OK, "ReferEventFlagStatus should succeed after iSetEventFlag");
            t.Equals(readGuestU32(env.rdram.data(), kStatusAddr + 12u), 0x6u,
                     "negative iSetEventFlag should publish the requested bits");

            R5900Context deleteCtx{};
            setRegU32(deleteCtx, 4, static_cast<uint32_t>(eid));
            DeleteEventFlag(env.rdram.data(), &deleteCtx, &env.runtime);

            cleanupRuntime(env);
        });

        tc.Run("PollEventFlag WEF_CLEAR clears only matched bits", [](TestCase &t)
        {
            TestEnv env;

            constexpr uint32_t kParamAddr = 0x1400u;
            constexpr uint32_t kResBitsAddr = 0x1410u;
            constexpr uint32_t kStatusAddr = 0x1420u;

            const uint32_t eventParam[3] = {
                0u, // attr
                0u, // option
                0x7u // init bits: 0b111
            };
            std::memcpy(env.rdram.data() + kParamAddr, eventParam, sizeof(eventParam));

            R5900Context createCtx{};
            setRegU32(createCtx, 4, kParamAddr);
            CreateEventFlag(env.rdram.data(), &createCtx, &env.runtime);
            const int32_t eid = getRegS32(createCtx, 2);
            t.IsTrue(eid > 0, "CreateEventFlag should return a valid id");

            R5900Context pollCtx{};
            setRegU32(pollCtx, 4, static_cast<uint32_t>(eid));
            setRegU32(pollCtx, 5, 0x1u);
            setRegU32(pollCtx, 6, WEF_OR | WEF_CLEAR);
            setRegU32(pollCtx, 7, kResBitsAddr);
            PollEventFlag(env.rdram.data(), &pollCtx, &env.runtime);
            t.Equals(getRegS32(pollCtx, 2), KE_OK, "PollEventFlag should succeed when condition is met");
            t.Equals(readGuestU32(env.rdram.data(), kResBitsAddr), 0x7u, "PollEventFlag should report bits before clear");

            R5900Context referCtx{};
            setRegU32(referCtx, 4, static_cast<uint32_t>(eid));
            setRegU32(referCtx, 5, kStatusAddr);
            ReferEventFlagStatus(env.rdram.data(), &referCtx, &env.runtime);
            t.Equals(getRegS32(referCtx, 2), KE_OK, "ReferEventFlagStatus should succeed");

            Ps2EventFlagInfo info{};
            std::memcpy(&info, env.rdram.data() + kStatusAddr, sizeof(info));
            t.Equals(info.currBits, 0x6u, "WEF_CLEAR should clear only requested bits, not all bits");

            R5900Context pollMissCtx{};
            setRegU32(pollMissCtx, 4, static_cast<uint32_t>(eid));
            setRegU32(pollMissCtx, 5, 0x1u);
            setRegU32(pollMissCtx, 6, WEF_OR);
            setRegU32(pollMissCtx, 7, 0u);
            PollEventFlag(env.rdram.data(), &pollMissCtx, &env.runtime);
            t.Equals(getRegS32(pollMissCtx, 2), KE_EVF_COND,
                     "after clearing bit 0, polling for bit 0 should fail condition");

            R5900Context deleteCtx{};
            setRegU32(deleteCtx, 4, static_cast<uint32_t>(eid));
            DeleteEventFlag(env.rdram.data(), &deleteCtx, &env.runtime);
            t.Equals(getRegS32(deleteCtx, 2), KE_OK, "DeleteEventFlag should succeed");

            cleanupRuntime(env);
        });

        tc.Run("VBlank deadline resumes the waiter and publishes flag tick and FIELD atomically", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(env.runtime.memory().initialize(), "runtime memory initialize should succeed");
            env.runtime.registerFunction(kVSyncWaitPc, schedulerVSyncWait);
            env.runtime.registerFunction(kVSyncResumePc, schedulerVSyncResume);

            g_resumedResult = -1;
            g_vsyncFlag = 0u;
            g_vsyncTick = 0u;
            g_vsyncCsr = 0u;
            R5900Context mainContext{};
            mainContext.pc = kVSyncWaitPc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
            env.runtime.eeScheduler().run();

            t.Equals(g_vsyncFlag, 1u, "VBlank start should set the registered guest flag");
            t.Equals(g_vsyncTick, 1ull, "the first centralized VBlank deadline should publish tick one");
            t.Equals(g_resumedResult, 0, "the first VBlank field should return even-field parity");
            t.Equals(g_vsyncCsr & 0x2000ull, 0x2000ull,
                     "the first VBlank should publish GS CSR.FIELD before resuming guest code");
        });

        tc.Run("VBlank backlog: lateness up to K periods stays on the grid, past K whole periods are skipped", [](TestCase &t)
        {
            using namespace std::chrono;
            const auto period = microseconds(16667);
            const steady_clock::time_point missed{seconds(100)};
            bool dropped = true;

            // Old rule (K = 0): on the grid up to one period, re-anchored to now past it.
            t.IsTrue(ps2xVBlankHostBase(missed, missed + milliseconds(10), 0u, &dropped) == missed && !dropped,
                     "K=0: 10 ms late stays on the grid");
            const auto now25 = missed + milliseconds(25);
            t.IsTrue(ps2xVBlankHostBase(missed, now25, 0u, &dropped) == now25 && dropped,
                     "K=0: 25 ms late is re-anchored to now (old behaviour)");

            // K = 3: the observed 17-31 ms battle lateness and anything up to 3 periods is paid back.
            t.IsTrue(ps2xVBlankHostBase(missed, now25, 3u, &dropped) == missed && !dropped,
                     "K=3: 25 ms late stays on the grid");
            t.IsTrue(ps2xVBlankHostBase(missed, missed + period * 3, 3u, &dropped) == missed && !dropped,
                     "K=3: exactly 3 periods late stays on the grid");

            // Past K: whole periods skipped, phase kept, result within one period before now.
            const auto now70 = missed + milliseconds(70);
            const auto base = ps2xVBlankHostBase(missed, now70, 3u, &dropped);
            t.IsTrue(dropped, "K=3: 70 ms late drops time");
            t.IsTrue(base == missed + period * 4, "K=3: 70 ms late skips 4 whole periods (phase kept)");
            t.IsTrue(base <= now70 && now70 - base < period, "the new base is within one period before now");
            const auto nowLong = missed + seconds(2);
            const auto baseLong = ps2xVBlankHostBase(missed, nowLong, 3u, &dropped);
            t.IsTrue(dropped && baseLong <= nowLong && nowLong - baseLong < period &&
                         (baseLong - missed) % period == steady_clock::duration::zero(),
                     "a 2 s stall leaves at most one VBlank due at once, on the original grid");
        });

        tc.Run("VBlank IRQ invocation completes before the resumed base context", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kIrqWaitPc, schedulerIrqWait);
            env.runtime.registerFunction(kIrqResumePc, schedulerIrqResume);
            env.runtime.registerFunction(kIntcHandlerPc, schedulerIntcHandler);

            g_dispatchTrace.clear();
            g_lastIntcArg.store(0u, std::memory_order_relaxed);
            R5900Context mainContext{};
            mainContext.pc = kIrqWaitPc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
            env.runtime.eeScheduler().run();

            const std::vector<int> expected{1, 2, 3};
            t.IsTrue(g_dispatchTrace == expected,
                     "the dispatcher should run wait, IRQ frame, then the resumed base context in exact order");
            t.Equals(g_lastIntcArg.load(std::memory_order_relaxed), 0xCAFEu,
                     "the IRQ frame should receive its registered argument");
        });

        tc.Run("IRQ callbacks use an isolated invocation stack", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kIrqStackWaitPc, schedulerIrqStackWait);
            env.runtime.registerFunction(kIrqStackResumePc, schedulerIrqStackResume);
            env.runtime.registerFunction(kIrqStackHandlerPc, schedulerIrqStackHandler);

            constexpr uint64_t guard = 0x1122334455667788ull;
            std::memcpy(env.rdram.data() + kIrqRegistrationGuardAddr, &guard, sizeof(guard));
            g_irqObservedSp = 0u;

            R5900Context mainContext{};
            mainContext.pc = kIrqStackWaitPc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
            env.runtime.eeScheduler().run();

            uint64_t guardAfter = 0u;
            std::memcpy(&guardAfter,
                        env.rdram.data() + kIrqRegistrationGuardAddr,
                        sizeof(guardAfter));
            t.IsTrue(g_irqObservedSp != 0u && g_irqObservedSp != kIrqRegistrationSp,
                     "IRQ handler must not reuse the transient stack captured at registration");
            t.Equals(guardAfter, guard,
                     "IRQ handler stack writes must not clobber the registering thread's live frame");
        });

        tc.Run("pending async callbacks execute sequentially on a reusable invocation stack", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kInvocationQueuePc, schedulerQueueManyInvocations);
            env.runtime.registerFunction(kInvocationQueueResumePc, schedulerInvocationQueueResume);
            env.runtime.registerFunction(kInvocationQueueHandlerPc, schedulerInvocationQueueHandler);

            g_invocationQueueRuns = 0u;
            g_invocationQueueSp = 0u;
            g_invocationQueueSpChanged = false;

            R5900Context mainContext{};
            mainContext.pc = kInvocationQueuePc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);

            bool exhausted = false;
            try
            {
                env.runtime.eeScheduler().run();
            }
            catch (const std::runtime_error &error)
            {
                exhausted = std::string_view(error.what()) == "EE invocation stack space exhausted";
            }

            t.IsFalse(exhausted, "queued callbacks must not consume one invocation stack per pending item");
            t.Equals(g_invocationQueueRuns, 96u, "every queued callback should execute exactly once");
            t.IsFalse(g_invocationQueueSpChanged, "sequential callbacks should reuse the same stack depth");
        });

        tc.Run("invocation sequence members share one stack", [](TestCase &t)
        {
            TestEnv env;
            const bool completed = runInvocationSequence(env, ~0u);

            t.IsTrue(completed, "a long invocation sequence must not exhaust invocation stack space");
            t.Equals(static_cast<uint32_t>(g_sequenceOrder.size()), kSequenceCount,
                     "every sequence member should run exactly once");
            for (uint32_t i = 0u; i < g_sequenceOrder.size(); ++i)
            {
                t.Equals(g_sequenceOrder[i], i, "sequence members should run in order");
            }
            t.IsTrue(g_sequenceExpectedSp != 0u, "the sequence's starting depth should have a stack");
            uint32_t sharedSpCount = 0u;
            for (const uint32_t sp : g_sequenceSps)
            {
                sharedSpCount += sp == g_sequenceExpectedSp ? 1u : 0u;
            }
            t.Equals(sharedSpCount, kSequenceCount,
                     "every sequence member should run on the stack for the depth the sequence starts at");
        });

        tc.Run("invocation sequence members keep a preset stack", [](TestCase &t)
        {
            TestEnv env;
            constexpr uint32_t kPresetIndex = kSequenceCount / 2u;
            const bool completed = runInvocationSequence(env, kPresetIndex);

            t.IsTrue(completed, "a long invocation sequence must not exhaust invocation stack space");
            t.Equals(static_cast<uint32_t>(g_sequenceSps.size()), kSequenceCount,
                     "every sequence member should run exactly once");
            if (g_sequenceSps.size() == kSequenceCount)
            {
                t.Equals(g_sequenceSps[kPresetIndex], kSequencePresetSp,
                         "a member with its own sp should keep it");
                t.Equals(g_sequenceSps[kPresetIndex - 1u], g_sequenceExpectedSp,
                         "the member before the preset one should use the shared stack");
                t.Equals(g_sequenceSps[kPresetIndex + 1u], g_sequenceExpectedSp,
                         "the member after the preset one should use the shared stack");
            }
        });

        tc.Run("self-deleted threads give their invocation stacks back", [](TestCase &t)
        {
            TestEnv env;
            const bool completed = runStackRecycling(env, recycleStartPlain, RecycleEnd::SelfDelete);
            cleanupRuntime(env);
            t.IsTrue(completed, "short-lived threads must not exhaust invocation stack space");
            t.Equals(g_recycleRuns, kRecycleRounds, "every worker must run");
            t.IsTrue(*std::max_element(g_recycleIdCounts.begin(), g_recycleIdCounts.end()) >= 2,
                     "the thread ids must have wrapped");
        });

        tc.Run("deleted threads give back stacks, a living thread keeps its own", [](TestCase &t)
        {
            TestEnv env;
            const bool completed = runStackRecycling(env, recycleStartHolder, RecycleEnd::Delete);
            cleanupRuntime(env);
            t.IsTrue(completed, "short-lived threads must not exhaust invocation stack space");
            t.Equals(g_recycleRuns, kRecycleRounds, "every worker must run");
            t.IsTrue(*std::max_element(g_recycleIdCounts.begin(), g_recycleIdCounts.end()) >= 2,
                     "the thread ids must have wrapped");
            t.IsFalse(g_recycleHeldSpReused, "a blocked thread's stack must not be handed out again");
        });

        tc.Run("terminated threads give their invocation stacks back", [](TestCase &t)
        {
            TestEnv env;
            const bool completed = runStackRecycling(env, recycleStartHolder, RecycleEnd::Terminate);
            cleanupRuntime(env);
            t.IsTrue(completed, "short-lived threads must not exhaust invocation stack space");
            t.Equals(g_recycleRuns, kRecycleRounds, "every worker must run");
            t.IsTrue(*std::max_element(g_recycleIdCounts.begin(), g_recycleIdCounts.end()) >= 2,
                     "the thread ids must have wrapped");
            t.IsFalse(g_recycleHeldSpReused, "a blocked thread's stack must not be handed out again");
        });

        tc.Run("a reissued thread id does not get a stack another thread still uses", [](TestCase &t)
        {
            TestEnv env;
            g_recycleParentDeletes = true;
            const bool completed = runStackRecycling(env, recycleStartParent, RecycleEnd::SelfDelete);
            cleanupRuntime(env);
            t.IsTrue(completed, "the run must not exhaust invocation stack space");
            t.IsTrue(g_recycleHeldSp != 0u && g_recycleSecondSp != 0u, "the parent must have run twice");
            t.IsTrue(g_recycleSecondSp != g_recycleHeldSp,
                     "a stack another thread's pointer is inside must not be handed out again");
        });

        tc.Run("a restarted thread does not get a stack another thread still uses", [](TestCase &t)
        {
            TestEnv env;
            g_recycleParentDeletes = false;
            const bool completed = runStackRecycling(env, recycleStartParent, RecycleEnd::SelfDelete);
            cleanupRuntime(env);
            t.IsTrue(completed, "the run must not exhaust invocation stack space");
            t.IsTrue(g_recycleHeldSp != 0u && g_recycleSecondSp != 0u, "the parent must have run twice");
            t.IsTrue(g_recycleSecondSp != g_recycleHeldSp,
                     "a stack another thread's pointer is inside must not be handed out again");
        });

        tc.Run("iSignalSema defers selection until IRQ return", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kISemaWaitPc, schedulerISemaWait);
            env.runtime.registerFunction(kISemaResumePc, schedulerISemaResume);
            env.runtime.registerFunction(kISemaDriverPc, schedulerISemaDriver);
            env.runtime.registerFunction(kISemaHandlerPc, schedulerISemaHandler);

            g_dispatchTrace.clear();
            g_resumedResult = -1;
            R5900Context mainContext{};
            mainContext.pc = kISemaWaitPc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
            env.runtime.eeScheduler().run();

            const std::vector<int> expected{1, 2, 3, 4, 5};
            t.IsTrue(g_dispatchTrace == expected,
                     "iSignalSema should make the waiter ready but finish the IRQ frame before selecting it");
            t.Equals(g_resumedResult, g_testSemaphoreId,
                     "the resumed waiter should receive the semaphore id from the direct FIFO handoff");
            const EeSemaphore *semaphore = env.runtime.eeScheduler().semaphore(g_testSemaphoreId);
            t.IsTrue(semaphore != nullptr, "the signaled semaphore should still exist");
            if (semaphore)
            {
                t.Equals(semaphore->count, 0, "direct handoff must not increment the semaphore count");
                t.Equals(static_cast<uint32_t>(semaphore->waiters.size()), 0u,
                         "the awakened waiter must be removed from the semaphore queue");
            }
        });

        tc.Run("event-flag completion writes observed bits before strict-priority resume", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kEventWaitPc, schedulerEventWait);
            env.runtime.registerFunction(kEventResumePc, schedulerEventResume);
            env.runtime.registerFunction(kEventProducerPc, schedulerEventProducer);

            g_dispatchTrace.clear();
            g_resumedResult = -1;
            R5900Context mainContext{};
            mainContext.pc = kEventWaitPc;
            env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
            env.runtime.eeScheduler().run();

            const std::vector<int> expected{1, 2, 3};
            t.IsTrue(g_dispatchTrace == expected,
                     "the higher-priority event waiter should resume at the producer scheduling point");
            t.Equals(g_resumedResult, KE_OK, "the resumed event waiter should receive KE_OK");
            t.Equals(readGuestU32(env.rdram.data(), kEventResultAddr), 0x6u,
                     "the event output should contain the bits observed before clear mode is applied");
            const EeEventFlag *flag = env.runtime.eeScheduler().eventFlag(g_testEventFlagId);
            t.IsTrue(flag != nullptr, "the event flag should still exist");
            if (flag)
            {
                t.Equals(flag->bits, 0x4u, "WEF_CLEAR should remove only the requested matched bit");
            }
        });

        tc.Run("EE Timer2 compare IRQ wakes a DelayThread-style semaphore wait", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(env.runtime.memory().initialize(), "runtime memory initialize should succeed");
            env.runtime.registerFunction(kTimer2WaitPc, schedulerTimer2Wait);
            env.runtime.registerFunction(kTimer2ResumePc, schedulerTimer2Resume);
            env.runtime.registerFunction(kTimer2HandlerPc, schedulerTimer2Handler);

            g_dispatchTrace.clear();
            g_resumedResult = -1;
            g_timer2Resumed.store(false, std::memory_order_release);
            R5900Context mainContext{};
            mainContext.pc = kTimer2WaitPc;
            std::atomic<bool> schedulerThrew{false};
            std::thread gameThread([&]()
            {
                try
                {
                    env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
                    env.runtime.eeScheduler().run();
                }
                catch (...)
                {
                    schedulerThrew.store(true, std::memory_order_release);
                }
            });

            const bool resumed = waitUntil([]()
            {
                return g_timer2Resumed.load(std::memory_order_acquire);
            }, std::chrono::milliseconds(150));
            if (!resumed)
            {
                env.runtime.requestStop();
            }
            gameThread.join();

            t.IsTrue(resumed, "Timer2 compare should dispatch INTC_TIM2 and wake the semaphore waiter");
            t.IsFalse(schedulerThrew.load(std::memory_order_acquire), "Timer2 IRQ path should not throw");
            const std::vector<int> expected{1, 2, 3};
            t.IsTrue(g_dispatchTrace == expected,
                     "Timer2 flow should run wait, interrupt handler, then the resumed thread");
            t.Equals(g_resumedResult, g_testSemaphoreId,
                     "the Timer2 handler should hand the semaphore directly to the waiter");
        });

        tc.Run("scheduler stop wakes an idle VSync wait without a timeout", [](TestCase &t)
        {
            TestEnv env;
            env.runtime.registerFunction(kIdleVSyncWaitPc, idleVSyncWait);

            R5900Context mainContext{};
            mainContext.pc = kIdleVSyncWaitPc;
            std::atomic<bool> schedulerDone{false};
            std::atomic<bool> schedulerThrew{false};
            std::thread gameThread([&]()
            {
                try
                {
                    env.runtime.eeScheduler().reset(env.rdram.data(), mainContext);
                    env.runtime.eeScheduler().run();
                }
                catch (...)
                {
                    schedulerThrew.store(true, std::memory_order_release);
                }
                schedulerDone.store(true, std::memory_order_release);
            });

            const bool becameIdle = waitUntil([&]() {
                const EeKernelSnapshot snapshot = env.runtime.eeScheduler().snapshot();
                return snapshot.runningThreadId == 0 &&
                       !snapshot.threads.empty() &&
                       snapshot.threads.front().waitReason == EeWaitReason::VSync;
            }, std::chrono::milliseconds(80));

            env.runtime.requestStop();
            gameThread.join();

            t.IsTrue(becameIdle, "VSync wait should leave the sole guest thread waiting");
            t.IsTrue(schedulerDone.load(std::memory_order_acquire),
                     "requestStop should wake the scheduler's event wait");
            t.IsFalse(schedulerThrew.load(std::memory_order_acquire),
                      "the scheduler stop path should not throw");

            cleanupRuntime(env);
        });
    });

    MiniTest::Case("PS2EeEventPass", [](TestCase &tc)
    {
        tc.Run("an event posted from another thread is processed at the next pass", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passPostEvent) == std::vector<int>({1, 3, 9}), "handler runs before guest code resumes");
            t.IsTrue(g_passCheckpointDue, "a posted event makes the next checkpoint due");
            t.Equals(g_passVSyncTick, static_cast<uint64_t>(0u), "processed at once, not at the next VBlank deadline");
        });

        tc.Run("a deadline due in cycles but early in host time still waits", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passEarlyDeadline) == std::vector<int>({1, 5, 9}), "alarm fires at the pass");
            t.IsTrue(g_passAlarmElapsed >= std::chrono::milliseconds(32), "not before its host time");
        });

        tc.Run("alarms and VBlank start and end fire in order", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passOrder) == std::vector<int>({1, 5, 2, 6, 7, 3, 9}),
                     "alarm, VBlank start, alarm, alarm, then VBlank end");
        });

        tc.Run("a deadline not yet due stays queued until its cycle", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passNotYetDue) == std::vector<int>({1, 8, 5, 9}), "alarm only after its cycles");
        });

        tc.Run("an EE timer interrupt is dispatched at the next pass", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passTimerStart) == std::vector<int>({1, 11, 9}), "timer handler before guest code");
        });

        tc.Run("a posted stop ends the loop before more guest code runs", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passStopEvent) == std::vector<int>({1}), "nothing after the stop");
        });

        tc.Run("a preemption that did not raise the checkpoint flag is still applied by the pass", [](TestCase &t)
        {
            TestEnv env;
            t.IsTrue(runEventPass(env, passPreempt) == std::vector<int>({1, 4, 9}), "higher-priority thread runs first");
        });
    });
}
