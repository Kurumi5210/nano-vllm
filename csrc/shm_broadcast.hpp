#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace dycp {

struct ShmTimeout : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One writer and one endpoint per reader, all on the same Linux host. Each
// handle owns a mapping reference, so an in-flight call can outlive close().
class ShmBroadcast {
public:
    static ShmBroadcast create(uint16_t num_readers, uint32_t capacity);
    static ShmBroadcast attach(const std::string& name, uint16_t rank);

    std::string name() const;
    void unlink_name(int timeout_ms);
    void close() { mapping_.reset(); }
    void abort();
    bool aborted() const;

    void send(const std::string& data, int timeout_ms);
    std::string recv(int timeout_ms);
    void ack(int64_t tick);
    int64_t completion(uint16_t rank) const;

private:
    struct Mapping;
    explicit ShmBroadcast(std::shared_ptr<Mapping> m) : mapping_(std::move(m)) {}
    Mapping& mapping() const;
    std::shared_ptr<Mapping> mapping_;
};

}  // namespace dycp
