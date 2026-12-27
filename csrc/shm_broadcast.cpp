#include "shm_broadcast.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace dycp {
namespace {

constexpr uint32_t format = 0x44594201;  // DYB v1
constexpr char prefix[] = "/nano_dycp_";

// Process-shared atomics must never fall back to process-local locks.
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(std::atomic<int64_t>::is_always_lock_free);

struct alignas(64) Header {
    std::atomic<uint32_t> version{0};
    uint16_t num_readers;
    uint32_t capacity;
    std::atomic<uint32_t> attached{0};
    std::atomic<uint32_t> abort_flag{0};
    std::atomic<uint64_t> published{0};
};

struct alignas(64) Reader {
    std::atomic<uint32_t> claimed{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<int64_t> completed{-1};
};

// The SHM layout is host-local. The payload (e.g. a Plan v1) stays opaque.
struct Frame {
    uint32_t version;
    uint32_t length;
};
static_assert(sizeof(Frame) == 8);

size_t mapping_size(uint16_t readers, uint32_t capacity) {
    if (!readers || capacity < sizeof(Frame))
        throw std::invalid_argument("need readers and space for an 8-byte frame header");
    return sizeof(Header) + readers * sizeof(Reader) + capacity;
}

[[noreturn]] void system_failure(const char* operation, int error = errno) {
    throw std::system_error(error, std::generic_category(), operation);
}

struct File {
    int fd;
    ~File() { ::close(fd); }
};

// Reject overlapping calls on a single endpoint, including from Python
// threads while the GIL is released. No peer ever waits on this flag.
struct Active {
    std::atomic_flag& busy;
    explicit Active(std::atomic_flag& flag) : busy(flag) {
        if (busy.test_and_set(std::memory_order_acquire))
            throw std::runtime_error("concurrent use of a ShmBroadcast endpoint");
    }
    ~Active() { busy.clear(std::memory_order_release); }
};

template <typename Ready>
void wait_until(Header& header, int timeout_ms, const char* operation, Ready ready) {
    using namespace std::chrono;
    if (timeout_ms < 0) throw std::invalid_argument("timeout_ms must be nonnegative");
    auto deadline = steady_clock::now() + milliseconds(timeout_ms);
    for (unsigned tries = 0;; ++tries) {
        if (header.abort_flag.load(std::memory_order_acquire))
            throw std::runtime_error("ShmBroadcast aborted");
        if (ready()) return;
        if (steady_clock::now() >= deadline) {
            header.abort_flag.store(1, std::memory_order_release);
            throw ShmTimeout(std::string("ShmBroadcast ") + operation + " timed out");
        }
        if (tries < 32)
            std::this_thread::yield();
        else
            std::this_thread::sleep_for(microseconds(50));
    }
}

}  // namespace

struct ShmBroadcast::Mapping {
    std::string name;
    pid_t process = ::getpid();
    int rank = -1;
    bool owns_name = false;
    // Cache validated dimensions locally. Another process must never be able
    // to change the bounds used for subsequent address calculations.
    uint16_t num_readers = 0;
    uint32_t capacity = 0;
    size_t length = 0;
    Header* header = nullptr;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;

    ~Mapping() {
        // Best effort fallback for a creator unwinding before unlink_name().
        if (owns_name && process == ::getpid()) ::shm_unlink(name.c_str());
        if (header) ::munmap(header, length);
    }

    void map(int fd, size_t size) {
        void* ptr = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) system_failure("mmap");
        length = size;
        header = static_cast<Header*>(ptr);
    }

    Reader *slot(uint16_t index) const {
        if (index >= num_readers) throw std::invalid_argument("invalid reader rank");
        auto *slots = reinterpret_cast<char *>(header) + sizeof(Header);
        return reinterpret_cast<Reader *>(slots + index * sizeof(Reader));
    }

    void require_writer(bool writer) const {
        if ((rank < 0) != writer)
            throw std::runtime_error(writer ? "creator only" : "reader only");
    }

    // Both the frame header and its payload can straddle the end of the ring.
    template <bool write, typename Buffer>
    void copy(uint64_t position, Buffer buffer, size_t n) const {
        char* ring = reinterpret_cast<char*>(header) + length - capacity;
        size_t start = position % capacity;
        size_t first = std::min(n, capacity - start);
        if constexpr (write) {
            std::memcpy(ring + start, buffer, first);
            if (first < n) std::memcpy(ring, buffer + first, n - first);
        } else {
            std::memcpy(buffer, ring + start, first);
            if (first < n) std::memcpy(buffer + first, ring, n - first);
        }
    }
};

ShmBroadcast::Mapping& ShmBroadcast::mapping() const {
    if (!mapping_) throw std::runtime_error("ShmBroadcast closed");
    if (mapping_->process != ::getpid())
        throw std::runtime_error("attach a fresh ShmBroadcast endpoint after fork");
    return *mapping_;
}

ShmBroadcast ShmBroadcast::create(uint16_t num_readers, uint32_t capacity) {
    auto length = mapping_size(num_readers, capacity);
    auto m = std::make_shared<Mapping>();
    std::random_device random;
    m->name = prefix + std::to_string(m->process) + "_" + std::to_string(random()) +
              "_" + std::to_string(random());
    File file{::shm_open(m->name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600)};
    if (file.fd < 0) system_failure("shm_open create");
    m->owns_name = true;
    if (::ftruncate(file.fd, length) != 0) system_failure("ftruncate");
    // Fail on ENOSPC here instead of taking SIGBUS on a later write.
    if (int error = ::posix_fallocate(file.fd, 0, length))
        system_failure("posix_fallocate", error);
    m->map(file.fd, length);
    auto* h = new (m->header) Header{};
    h->num_readers = m->num_readers = num_readers;
    h->capacity = m->capacity = capacity;
    for (uint16_t i = 0; i < num_readers; ++i) new (m->slot(i)) Reader{};
    h->version.store(format, std::memory_order_release);
    return ShmBroadcast(std::move(m));
}

ShmBroadcast ShmBroadcast::attach(const std::string& name, uint16_t rank) {
    if (name.find(prefix) != 0 || name.find('/', 1) != std::string::npos ||
        name.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid ShmBroadcast name");
    auto m = std::make_shared<Mapping>();
    m->name = name;
    m->rank = rank;
    File file{::shm_open(name.c_str(), O_RDWR, 0)};
    if (file.fd < 0) system_failure("shm_open attach");
    struct stat st{};
    if (::fstat(file.fd, &st) != 0) system_failure("fstat");
    if (st.st_size < static_cast<off_t>(sizeof(Header)))
        throw std::runtime_error("short ShmBroadcast header");
    m->map(file.fd, st.st_size);
    auto& h = *m->header;
    if (h.version.load(std::memory_order_acquire) != format)
        throw std::runtime_error("incompatible ShmBroadcast version");
    m->num_readers = h.num_readers;
    m->capacity = h.capacity;
    if (mapping_size(m->num_readers, m->capacity) != m->length)
        throw std::runtime_error("incompatible ShmBroadcast layout");
    if (h.abort_flag.load(std::memory_order_acquire))
        throw std::runtime_error("ShmBroadcast aborted");
    if (m->slot(rank)->claimed.exchange(1))
        throw std::runtime_error("reader rank already attached");
    h.attached.fetch_add(1, std::memory_order_release);
    return ShmBroadcast(std::move(m));
}

std::string ShmBroadcast::name() const { return mapping().name; }

void ShmBroadcast::unlink_name(int timeout_ms) {
    auto& m = mapping();
    m.require_writer(true);
    Active active(m.busy);
    if (!m.owns_name) return;
    auto& h = *m.header;
    auto attached = [&] {
        return h.attached.load(std::memory_order_acquire) == m.num_readers;
    };
    if (!attached()) wait_until(h, timeout_ms, "attach", attached);
    if (::shm_unlink(m.name.c_str()) != 0 && errno != ENOENT)
        system_failure("shm_unlink");
    m.owns_name = false;
}

void ShmBroadcast::abort() {
    mapping().header->abort_flag.store(1, std::memory_order_release);
}

bool ShmBroadcast::aborted() const {
    return mapping().header->abort_flag.load(std::memory_order_acquire);
}

void ShmBroadcast::send(const std::string& data, int timeout_ms) {
    auto& m = mapping();
    m.require_writer(true);
    Active active(m.busy);
    auto& h = *m.header;
    if (data.size() > m.capacity - sizeof(Frame))
        throw std::invalid_argument("frame exceeds ring capacity");
    Frame frame{format, static_cast<uint32_t>(data.size())};
    auto write = h.published.load(std::memory_order_relaxed);
    auto end = write + sizeof(Frame) + data.size();
    // The slowest copied cursor protects all bytes still visible to readers.
    wait_until(h, timeout_ms, "send", [&] {
        for (uint16_t i = 0; i < m.num_readers; ++i)
            if (end - m.slot(i)->copied.load(std::memory_order_acquire) > m.capacity)
                return false;
        return true;
    });
    m.copy<true>(write, reinterpret_cast<const char*>(&frame), sizeof(Frame));
    m.copy<true>(write + sizeof(Frame), data.data(), data.size());
    h.published.store(end, std::memory_order_release);
}

std::string ShmBroadcast::recv(int timeout_ms) {
    auto& m = mapping();
    m.require_writer(false);
    Active active(m.busy);
    auto& h = *m.header;
    auto& reader = *m.slot(m.rank);
    auto read = reader.copied.load(std::memory_order_relaxed);
    uint64_t available;
    wait_until(h, timeout_ms, "recv", [&] {
        available = h.published.load(std::memory_order_acquire) - read;
        return available != 0;
    });
    Frame frame;
    m.copy<false>(read, reinterpret_cast<char*>(&frame), sizeof(Frame));
    if (frame.version != format || available > m.capacity ||
        available < sizeof(Frame) + frame.length) {
        abort();
        throw std::runtime_error("invalid ShmBroadcast frame");
    }
    std::string data(frame.length, '\0');
    m.copy<false>(read + sizeof(Frame), data.data(), data.size());
    reader.copied.store(read + sizeof(Frame) + data.size(), std::memory_order_release);
    return data;
}

void ShmBroadcast::ack(int64_t tick) {
    auto& m = mapping();
    m.require_writer(false);
    if (tick < 0) throw std::invalid_argument("negative completion tick");
    auto& done = m.slot(m.rank)->completed;
    auto previous = done.load(std::memory_order_relaxed);
    while (previous < tick &&
           !done.compare_exchange_weak(previous, tick, std::memory_order_release,
                                       std::memory_order_relaxed)) {}
}

int64_t ShmBroadcast::completion(uint16_t rank) const {
    return mapping().slot(rank)->completed.load(std::memory_order_acquire);
}

}  // namespace dycp
