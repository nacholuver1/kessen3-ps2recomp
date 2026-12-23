// Disc read-ahead. A slow host disk (a spinning drive, a busy one) can take 100 ms or more for one read; the game
// thread waits on it and the sound skips. Once reads run on from each other, a worker thread keeps the next stretch
// of the file in memory, so a slow moment on the disk is spent before the game asks for the data.
// Cached data is keyed by path: disc files must not be replaced or change while the program runs (they are the
// player's disc image; the program never writes them).
// PS2X_CD_READAHEAD=0: read straight from the file, as before.
// Testing only: PS2X_CD_STALL_MS=N delays a physical read by N ms, at most once per PS2X_CD_STALL_EVERY_MS
// (default 3000; 0 = every read).
#include "DiscReadAhead.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    constexpr uint64_t kChunkBytes = 256u * 1024u;
    constexpr uint64_t kAheadChunks = 32u;  // 8 MB ahead of each sequential reader
    constexpr size_t kStreams = 4u;         // readers followed at once
    constexpr size_t kCacheChunks = 192u;   // 48 MB; more than every reader's window together

    long envNumber(const char *name, long fallback) noexcept
    {
        const char *v = std::getenv(name);
        return v ? std::strtol(v, nullptr, 10) : fallback;
    }

    void injectStall() noexcept
    {
        static const long stallMs = envNumber("PS2X_CD_STALL_MS", 0);
        if (stallMs <= 0)
            return;
        static const long everyMs = envNumber("PS2X_CD_STALL_EVERY_MS", 3000);
        static std::mutex m;
        static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m);
            const auto now = std::chrono::steady_clock::now();
            if (everyMs > 0 && now - last < std::chrono::milliseconds(everyMs))
                return;
            last = now;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(stallMs));
    }

    // One physical read. Returns the bytes read, or -1 if the seek failed.
    std::streamsize readAt(std::ifstream &file, uint64_t offset, uint8_t *dst, size_t count)
    {
        injectStall();
        file.clear();
        file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!file.good())
            return -1;
        file.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(count));
        return file.gcount();
    }

    // Open, seek, read: false if the file cannot be opened or positioned; a short read is not an error.
    bool readDirect(const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t count, size_t *got)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
            return false;
        const std::streamsize n = readAt(file, offset, dst, count);
        if (n < 0)
            return false;
        if (got)
            *got += static_cast<size_t>(n);
        return true;
    }

    using Key = std::pair<size_t, uint64_t>; // file, chunk

    struct Chunk
    {
        std::vector<uint8_t> data;
        bool loading = true;
        bool whole = false; // false after loading: the read failed, the data must not be used
        uint64_t used = 0;
    };

    struct File
    {
        std::filesystem::path path;
        uint64_t size = 0;
    };

    struct Stream
    {
        size_t file = 0;
        uint64_t end = 0; // where its last read stopped
        uint64_t used = 0;
        bool sequential = false;
    };

    struct Cache
    {
        std::mutex mutex;
        std::condition_variable changed; // a chunk arrived or failed
        std::condition_variable work;    // the worker has something new to look at
        std::map<Key, std::shared_ptr<Chunk>> chunks;
        std::vector<File> files;
        std::vector<Stream> streams;
        std::set<Key> unreadable; // the worker leaves these alone; a successful foreground read clears one
        uint64_t tick = 0;
        uint64_t generation = 0; // bumped by every read; the worker sleeps until it moves
        bool stopping = false;   // the process is exiting

        // Mutex held. Drops the longest unused chunk that is not being read.
        void trim()
        {
            while (chunks.size() > kCacheChunks)
            {
                auto oldest = chunks.end();
                for (auto it = chunks.begin(); it != chunks.end(); ++it)
                    if (!it->second->loading && (oldest == chunks.end() || it->second->used < oldest->second->used))
                        oldest = it;
                if (oldest == chunks.end())
                    return;
                chunks.erase(oldest);
            }
        }

        // Mutex held on entry and exit, released around the disk read. Only a whole chunk stays in the cache.
        std::shared_ptr<Chunk> load(std::unique_lock<std::mutex> &lock, const Key &key, std::ifstream &file)
        {
            auto chunk = std::make_shared<Chunk>();
            const uint64_t offset = key.second * kChunkBytes;
            const uint64_t size = files[key.first].size;
            const size_t want = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, size > offset ? size - offset : 0u));
            chunk->used = ++tick;
            chunks[key] = chunk;
            lock.unlock();
            bool whole = false;
            try
            {
                chunk->data.resize(want);
                whole = want != 0u && readAt(file, offset, chunk->data.data(), want) == static_cast<std::streamsize>(want);
            }
            catch (...)
            {
            }
            lock.lock();
            chunk->loading = false;
            chunk->whole = whole;
            changed.notify_all(); // before anything below can throw: waiters must never stay asleep
            if (!whole)
            {
                chunks.erase(key);
                unreadable.insert(key);
            }
            else
                unreadable.erase(key);
            trim();
            return chunk;
        }

        // Mutex held. The missing chunk that is needed soonest: nearest first across all sequential readers, so one
        // reader's far end is never fetched while another is about to run out. Ties: the latest reader.
        bool nextWanted(Key &out)
        {
            std::array<const Stream *, kStreams> order{};
            size_t n = 0;
            for (const Stream &s : streams)
                if (s.sequential)
                    order[n++] = &s;
            std::sort(order.begin(), order.begin() + n, [](const Stream *a, const Stream *b) { return a->used > b->used; });
            for (uint64_t ahead = 0; ahead < kAheadChunks; ++ahead)
                for (size_t i = 0; i < n; ++i)
                {
                    const Stream *s = order[i];
                    const uint64_t c = s->end / kChunkBytes + ahead;
                    if (c * kChunkBytes < files[s->file].size && chunks.count(Key{s->file, c}) == 0u &&
                        unreadable.count(Key{s->file, c}) == 0u)
                    {
                        out = Key{s->file, c};
                        return true;
                    }
                }
            return false;
        }

        void run()
        {
            std::ifstream file;
            size_t open = static_cast<size_t>(-1);
            std::unique_lock<std::mutex> lock(mutex);
            while (!stopping)
            {
                Key key{};
                if (!nextWanted(key))
                {
                    const uint64_t seen = generation;
                    work.wait(lock, [&] { return stopping || generation != seen; });
                    continue;
                }
                if (open != key.first || !file.is_open())
                {
                    const std::filesystem::path path = files[key.first].path;
                    lock.unlock();
                    file.close();
                    file.clear();
                    file.open(path, std::ios::binary);
                    lock.lock();
                    open = key.first;
                    if (!file.is_open())
                    {
                        unreadable.insert(key);
                        continue;
                    }
                    if (chunks.count(key) != 0u)
                        continue;
                }
                load(lock, key, file);
            }
        }

        // Mutex held on entry and exit, released while a new file is sized. Index of the file, or -1.
        size_t fileIndex(std::unique_lock<std::mutex> &lock, const std::filesystem::path &path)
        {
            auto find = [&]
            {
                for (size_t i = 0; i < files.size(); ++i)
                    if (files[i].path == path)
                        return i;
                return static_cast<size_t>(-1);
            };
            size_t index = find();
            if (index != static_cast<size_t>(-1))
                return index;
            lock.unlock();
            std::error_code ec;
            const uint64_t size = std::filesystem::file_size(path, ec);
            lock.lock();
            index = find();
            if (index != static_cast<size_t>(-1) || ec)
                return index;
            files.push_back(File{path, size});
            return files.size() - 1u;
        }

        // Mutex held. A read that starts where an earlier one stopped (or a little after) continues that reader.
        void follow(size_t file, uint64_t offset, size_t count)
        {
            const uint64_t end = offset + count;
            Stream *match = nullptr;
            for (Stream &s : streams)
                if (s.file == file && offset >= s.end && offset - s.end <= kChunkBytes)
                    match = &s;
            if (match)
                match->sequential = true;
            else
            {
                if (streams.size() < kStreams)
                    match = &streams.emplace_back();
                else
                    match = &*std::min_element(streams.begin(), streams.end(),
                                               [](const Stream &a, const Stream &b) { return a.used < b.used; });
                *match = Stream{file, end, 0, false};
            }
            match->end = end;
            match->used = ++tick;
            ++generation;
            work.notify_one();
        }

        bool read(const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t count, size_t *got)
        {
            std::ifstream file; // opened only if a chunk has to be read here; declared first: closed after unlocking
            std::unique_lock<std::mutex> lock(mutex);
            const size_t index = fileIndex(lock, path);
            if (index == static_cast<size_t>(-1) || count == 0u || offset >= files[index].size)
            {
                lock.unlock();
                return readDirect(path, offset, dst, count, got);
            }
            size_t done = 0;
            while (done < count && offset + done < files[index].size)
            {
                const uint64_t at = offset + done;
                const Key key{index, at / kChunkBytes};
                std::shared_ptr<Chunk> chunk;
                auto it = chunks.find(key);
                if (it != chunks.end())
                {
                    chunk = it->second;
                    changed.wait(lock, [&] { return !chunk->loading; });
                }
                else
                {
                    if (!file.is_open())
                    {
                        lock.unlock();
                        file.open(path, std::ios::binary);
                        lock.lock();
                        if (!file.is_open())
                            return false;
                        continue;
                    }
                    chunk = load(lock, key, file);
                }
                const size_t within = static_cast<size_t>(at - key.second * kChunkBytes);
                if (!chunk->whole || within >= chunk->data.size())
                {
                    // Whatever went wrong while caching, the result is the plain read's.
                    lock.unlock();
                    return readDirect(path, at, dst + done, count - done, got);
                }
                chunk->used = ++tick;
                const size_t take = std::min(count - done, chunk->data.size() - within);
                std::memcpy(dst + done, chunk->data.data() + within, take);
                done += take;
                if (got)
                    *got = done;
            }
            follow(index, offset, done);
            return true;
        }
    };

    Cache *g_cache = nullptr;
    std::thread *g_worker = nullptr;

    // Normal exit: the worker must be gone before the C++ library tears down.
    void stopWorker() noexcept
    {
        try
        {
            {
                std::lock_guard<std::mutex> lock(g_cache->mutex);
                g_cache->stopping = true;
            }
            g_cache->work.notify_all();
            g_worker->join();
        }
        catch (...)
        {
        }
    }

    Cache *cache() noexcept
    {
        // The cache and the thread object are leaked on purpose: a reader may still be inside at exit.
        static Cache *const instance = []() noexcept -> Cache *
        {
            if (envNumber("PS2X_CD_READAHEAD", 1) == 0)
                return nullptr;
            try
            {
                auto made = std::make_unique<Cache>();
                g_worker = new std::thread(
                    [c = made.get()]
                    {
                        try
                        {
                            c->run();
                        }
                        catch (...)
                        {
                            // Out of memory: no more read-ahead; reads go on loading their own chunks.
                        }
                    });
                g_cache = made.release();
                if (std::atexit(stopWorker) != 0)
                {
                    stopWorker(); // no way to stop it at exit: run without read-ahead
                    return nullptr;
                }
                return g_cache;
            }
            catch (...)
            {
                return nullptr;
            }
        }();
        return instance;
    }
}

void ps2xDiscInjectStall() noexcept
{
    injectStall();
}

bool ps2xDiscRead(const std::filesystem::path &path, uint64_t offset, uint8_t *dst, size_t count,
                  size_t *got) noexcept
{
    if (got)
        *got = 0;
    try
    {
        Cache *const c = cache();
        return c ? c->read(path, offset, dst, count, got) : readDirect(path, offset, dst, count, got);
    }
    catch (...)
    {
        return false;
    }
}
