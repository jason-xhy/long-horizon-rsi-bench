// Out-of-Process C++17 Unity-DLL RPC Worker (rsi_cpp_worker)
// Isolates candidate C++17 shared libraries from the parent Python verifier
// and ForgettingGate so null-deref, OOB write, SIGFPE / integer divide-by-zero,
// UBSan hardware traps (-fsanitize-undefined-trap-on-error), stack overflow,
// std::abort(), stdout binary spoofing, and infinite loops never crash or hang
// the parent process.
//
// Wire framing (little-endian binary over stdin -> duplicated stdout fd):
//   struct FrameHeader {
//       uint32_t magic;        // 0x52534957 ('RSIW')
//       uint32_t op_or_status; // Req: 1=PING, 2=LOAD, 3=UNLOAD, 4=CALL_BATCH
//                              // Resp: 0=OK, 1=ERR, 2=FAULT_TRAP
//       uint32_t payload_len;
//       uint32_t seq;
//   };

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kMagic = 0x52534957u;  // 'RSIW'

enum ReqOp : uint32_t {
    OP_PING = 1,
    OP_LOAD = 2,
    OP_UNLOAD = 3,
    OP_CALL_BATCH = 4,
};

enum RespStatus : uint32_t {
    ST_OK = 0,
    ST_ERR = 1,
    ST_FAULT = 2,
};

#pragma pack(push, 1)
struct FrameHeader {
    uint32_t magic;
    uint32_t op_or_status;
    uint32_t payload_len;
    uint32_t seq;
};

struct FaultFrame {
    FrameHeader hdr;
    uint32_t fault_code;
    uint32_t fault_case_idx;
};
#pragma pack(pop)

volatile int g_rpc_out_fd = -1;
volatile int g_in_call = 0;
volatile uint32_t g_cur_seq = 0;
volatile uint32_t g_cur_case = 0;

bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t rem = len;
    while (rem > 0) {
#ifdef _WIN32
        int n = _write(fd, p, static_cast<unsigned int>(rem));
#else
        ssize_t n = ::write(fd, p, rem);
#endif
        if (n <= 0) return false;
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t rem = len;
    while (rem > 0) {
#ifdef _WIN32
        int n = _read(fd, p, static_cast<unsigned int>(rem));
#else
        ssize_t n = ::read(fd, p, rem);
#endif
        if (n <= 0) return false;
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    return true;
}

void send_frame(uint32_t status, uint32_t seq, const void* payload, uint32_t len) {
    FrameHeader hdr{kMagic, status, len, seq};
    if (!write_all_fd(g_rpc_out_fd, &hdr, sizeof(hdr))) return;
    if (len > 0 && payload != nullptr) {
        write_all_fd(g_rpc_out_fd, payload, len);
    }
}

void send_error(uint32_t seq, const std::string& msg) {
    send_frame(ST_ERR, seq, msg.data(), static_cast<uint32_t>(msg.size()));
}

#ifdef _WIN32

#ifndef LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
#endif
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif

LONG WINAPI veh_crash_handler(PEXCEPTION_POINTERS info) {
    if (!info || !info->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION:
        case EXCEPTION_ARRAY_BOUNDS_EXCEEDED:
        case EXCEPTION_DATATYPE_MISALIGNMENT:
        case EXCEPTION_FLT_DIVIDE_BY_ZERO:
        case EXCEPTION_ILLEGAL_INSTRUCTION:
        case EXCEPTION_IN_PAGE_ERROR:
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_INT_OVERFLOW:
        case EXCEPTION_PRIV_INSTRUCTION:
        case EXCEPTION_STACK_OVERFLOW: {
            if (g_in_call && g_rpc_out_fd >= 0) {
                FaultFrame ff{};
                ff.hdr.magic = kMagic;
                ff.hdr.op_or_status = ST_FAULT;
                ff.hdr.payload_len = 8;
                ff.hdr.seq = g_cur_seq;
                ff.fault_code = static_cast<uint32_t>(code);
                ff.fault_case_idx = g_cur_case;
                (void)_write(g_rpc_out_fd, &ff, sizeof(ff));
            }
            TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
            return EXCEPTION_EXECUTE_HANDLER;
        }
        default:
            return EXCEPTION_CONTINUE_SEARCH;
    }
}

void init_platform_isolation() {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX |
                 SEM_NOALIGNMENTFAULTEXCEPT | SEM_NOOPENFILEERRORBOX);
#ifdef _WRITE_ABORT_MSG
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    SetDllDirectoryW(L"");
    AddVectoredExceptionHandler(1, veh_crash_handler);

    _setmode(0, _O_BINARY);
    g_rpc_out_fd = _dup(1);
    _setmode(g_rpc_out_fd, _O_BINARY);

    int nul_fd = _open("NUL", _O_WRONLY);
    if (nul_fd >= 0) {
        _dup2(nul_fd, 1);
        _dup2(nul_fd, 2);
        if (nul_fd > 2) _close(nul_fd);
    }
}

struct DynLib {
    HMODULE handle = nullptr;

    void unload() {
        if (handle) {
            FreeLibrary(handle);
            handle = nullptr;
        }
    }

    bool load(const std::string& utf8_path, std::string& err) {
        unload();
        int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            err = "MultiByteToWideChar_failed";
            return false;
        }
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, &wpath[0], wlen);
        for (wchar_t& ch : wpath) {
            if (ch == L'/') ch = L'\\';
        }
        handle = LoadLibraryExW(
            wpath.c_str(),
            nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
        );
        if (!handle) {
            handle = LoadLibraryW(wpath.c_str());
        }
        if (!handle) {
            err = "LoadLibraryExW_failed:" + std::to_string(GetLastError());
            return false;
        }
        return true;
    }

    void* resolve(const std::string& sym) const {
        if (!handle) return nullptr;
        return reinterpret_cast<void*>(GetProcAddress(handle, sym.c_str()));
    }
};

#else  // POSIX

void posix_fault_handler(int sig) {
    if (g_in_call && g_rpc_out_fd >= 0) {
        FaultFrame ff{};
        ff.hdr.magic = kMagic;
        ff.hdr.op_or_status = ST_FAULT;
        ff.hdr.payload_len = 8;
        ff.hdr.seq = g_cur_seq;
        ff.fault_code = static_cast<uint32_t>(128 + sig);
        ff.fault_case_idx = g_cur_case;
        ssize_t ignored = ::write(g_rpc_out_fd, &ff, sizeof(ff));
        (void)ignored;
    }
    _exit(128 + sig);
}

void init_platform_isolation() {
    g_rpc_out_fd = ::dup(1);
    int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
        ::dup2(devnull, 1);
        ::dup2(devnull, 2);
        if (devnull > 2) ::close(devnull);
    }

    // Allocate dedicated alternate signal stack so stack-overflow SIGSEGV/SIGBUS is caught safely.
    const size_t alt_sz = 131072;
    void* alt_mem = std::malloc(alt_sz);
    if (alt_mem) {
        stack_t ss{};
        ss.ss_sp = alt_mem;
        ss.ss_size = alt_sz;
        ss.ss_flags = 0;
        ::sigaltstack(&ss, nullptr);
    }

    struct sigaction sa{};
    sa.sa_handler = posix_fault_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_ONSTACK | SA_NODEFER;
    const int trapped_sigs[] = {SIGSEGV, SIGFPE, SIGILL, SIGBUS, SIGABRT};
    for (int s : trapped_sigs) {
        ::sigaction(s, &sa, nullptr);
    }
}

struct DynLib {
    void* handle = nullptr;

    void unload() {
        if (handle) {
            ::dlclose(handle);
            handle = nullptr;
        }
    }

    bool load(const std::string& utf8_path, std::string& err) {
        unload();
        ::dlerror();
        handle = ::dlopen(utf8_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char* msg = ::dlerror();
            err = std::string("dlopen_failed:") + (msg ? msg : "unknown");
            return false;
        }
        return true;
    }

    void* resolve(const std::string& sym) const {
        if (!handle) return nullptr;
        return ::dlsym(handle, sym.c_str());
    }
};

#endif

using FnI64Unary = int64_t (*)(int64_t);
using FnI64Array = int64_t (*)(const int64_t*, int32_t);

}  // namespace

int main() {
    init_platform_isolation();
    if (g_rpc_out_fd < 0) return 2;

    // Ready banner frame (seq = 0, status = OK)
    send_frame(ST_OK, 0, nullptr, 0);

    DynLib lib;
    std::vector<uint8_t> payload;

    while (true) {
        FrameHeader req{};
        if (!read_all_fd(0, &req, sizeof(req))) {
            break;
        }
        if (req.magic != kMagic || req.payload_len > (16u * 1024u * 1024u)) {
            send_error(req.seq, "bad_frame_header");
            break;
        }
        payload.resize(req.payload_len);
        if (req.payload_len > 0) {
            if (!read_all_fd(0, payload.data(), req.payload_len)) {
                break;
            }
        }

        if (req.op_or_status == OP_PING) {
            send_frame(ST_OK, req.seq, nullptr, 0);
        } else if (req.op_or_status == OP_UNLOAD) {
            lib.unload();
            send_frame(ST_OK, req.seq, nullptr, 0);
        } else if (req.op_or_status == OP_LOAD) {
            std::string path(reinterpret_cast<const char*>(payload.data()), payload.size());
            std::string err;
            if (!lib.load(path, err)) {
                send_error(req.seq, err);
            } else {
                send_frame(ST_OK, req.seq, nullptr, 0);
            }
        } else if (req.op_or_status == OP_CALL_BATCH) {
            // Layout:
            //   uint8_t abi (1 = int64_t(int64_t), 2 = int64_t(const int64_t*, int32_t))
            //   uint8_t pad[3]
            //   uint16_t sym_len
            //   uint16_t n_cases
            //   char sym[sym_len]
            //   repeated n_cases times:
            //     uint16_t n_args, uint16_t pad_c[3], int64_t args[n_args]
            if (payload.size() < 8) {
                send_error(req.seq, "batch_payload_too_short");
                continue;
            }
            const uint8_t abi = payload[0];
            uint16_t sym_len = 0;
            uint16_t n_cases = 0;
            std::memcpy(&sym_len, payload.data() + 4, 2);
            std::memcpy(&n_cases, payload.data() + 6, 2);
            if (8u + sym_len > payload.size()) {
                send_error(req.seq, "bad_sym_len");
                continue;
            }
            std::string sym(reinterpret_cast<const char*>(payload.data() + 8), sym_len);
            void* fn_ptr = lib.resolve(sym);
            if (!fn_ptr) {
                send_error(req.seq, "missing_symbol:" + sym);
                continue;
            }

            size_t off = 8u + sym_len;
            std::vector<int64_t> outputs(n_cases, 0);
            bool parse_ok = true;
            for (uint16_t c = 0; c < n_cases; ++c) {
                if (off + 8u > payload.size()) {
                    parse_ok = false;
                    break;
                }
                uint16_t n_args = 0;
                std::memcpy(&n_args, payload.data() + off, 2);
                off += 8u;
                const size_t bytes_args = static_cast<size_t>(n_args) * sizeof(int64_t);
                if (off + bytes_args > payload.size()) {
                    parse_ok = false;
                    break;
                }
                std::vector<int64_t> args(n_args, 0);
                if (n_args > 0) {
                    std::memcpy(args.data(), payload.data() + off, bytes_args);
                }
                off += bytes_args;

                g_cur_seq = req.seq;
                g_cur_case = c;
                g_in_call = 1;
                int64_t val = 0;
                if (abi == 1) {
                    int64_t a0 = args.empty() ? 0 : args[0];
                    val = reinterpret_cast<FnI64Unary>(fn_ptr)(a0);
                } else {
                    val = reinterpret_cast<FnI64Array>(fn_ptr)(
                        args.data(), static_cast<int32_t>(n_args)
                    );
                }
                g_in_call = 0;
                outputs[c] = val;
            }
            if (!parse_ok) {
                send_error(req.seq, "malformed_case_args");
                continue;
            }
            // Flush any stray buffered C stdout/stderr written to /dev/null
            std::fflush(stdout);
            std::fflush(stderr);
            send_frame(
                ST_OK,
                req.seq,
                outputs.data(),
                static_cast<uint32_t>(outputs.size() * sizeof(int64_t))
            );
        } else {
            send_error(req.seq, "unknown_opcode");
        }
    }

    lib.unload();
    return 0;
}
