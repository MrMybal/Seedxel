#include "sx/core/process.hpp"

#include "sx/core/paths.hpp"

#include <algorithm>
#include <atomic>
#include <random>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace sx {

namespace {

constexpr std::size_t kMaxOutput = 256u * 1024u;

void append_output(std::string& out, const char* data, std::size_t n) {
    out.append(data, n);
    if (out.size() > 2u * kMaxOutput) out.erase(0, out.size() - kMaxOutput);
}

#ifdef _WIN32
// Quoting rules of CommandLineToArgvW.
std::wstring quote_argument(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    std::size_t slashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') { ++slashes; continue; }
        out.append(c == L'"' ? 2u * slashes + 1u : slashes, L'\\');
        slashes = 0;
        out.push_back(c);
    }
    out.append(2u * slashes, L'\\');
    return out + L"\"";
}

struct Handle {
    HANDLE h = nullptr;
    ~Handle() { close(); }
    void close() {
        if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = nullptr;
    }
};
#endif

} // namespace

#ifdef _WIN32

ProcessResult run_process(const std::string& program, const std::vector<std::string>& args, std::chrono::milliseconds timeout,
                          const std::filesystem::path& working_directory) {
    ProcessResult res;
    std::wstring exe = path_from_utf8(program).wstring();
    if (exe.find_first_of(L"\\/") == std::wstring::npos) {
        // PATH only: without an explicit list, SearchPathW also looks in the current folder.
        std::vector<wchar_t> dirs(32768), found(32768);
        const DWORD dirs_len = GetEnvironmentVariableW(L"PATH", dirs.data(), static_cast<DWORD>(dirs.size()));
        const DWORD n = dirs_len == 0 || dirs_len >= dirs.size() ? 0u
            : SearchPathW(dirs.data(), exe.c_str(), L".exe", static_cast<DWORD>(found.size()), found.data(), nullptr);
        if (n == 0 || n >= found.size()) {
            res.error = "program not found: " + program;
            return res;
        }
        exe = found.data();
    }
    // Batch files would go through cmd.exe, which reads the arguments again with other rules.
    const std::wstring ext = std::filesystem::path(exe).extension().wstring();
    if (_wcsicmp(ext.c_str(), L".bat") == 0 || _wcsicmp(ext.c_str(), L".cmd") == 0) {
        res.error = "batch files cannot be started: " + program;
        return res;
    }
    std::wstring cmd = quote_argument(exe);
    for (const auto& a : args) cmd += L" " + quote_argument(path_from_utf8(a).wstring());

    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    Handle read_end, write_end, nul, job;
    if (!CreatePipe(&read_end.h, &write_end.h, &sa, 0) || !SetHandleInformation(read_end.h, HANDLE_FLAG_INHERIT, 0)) {
        res.error = "cannot create a pipe";
        return res;
    }
    nul.h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);

    // The job stops the whole process tree when it is closed.
    job.h = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job.h || !SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        res.error = "cannot create a job object";
        return res;
    }

    HANDLE inherited[] = {write_end.h, nul.h};
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_storage(attr_size);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul.h;
    si.StartupInfo.hStdOutput = write_end.h;
    si.StartupInfo.hStdError = write_end.h;
    si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_storage.data());
    if (!InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &attr_size) ||
        !UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited), nullptr, nullptr)) {
        res.error = "cannot prepare the process";
        return res;
    }
    PROCESS_INFORMATION pi{};
    const std::wstring dir = working_directory.wstring();
    const BOOL created = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        dir.empty() ? nullptr : dir.c_str(), &si.StartupInfo, &pi);
    const DWORD create_error = created ? 0u : GetLastError();
    DeleteProcThreadAttributeList(si.lpAttributeList);
    if (!created) {
        res.error = "cannot start " + program + " (Windows error " + std::to_string(create_error) + ")";
        return res;
    }
    Handle process{pi.hProcess}, thread{pi.hThread};
    // Without the job a timeout could not stop what the program starts, so do not let it run.
    if (!AssignProcessToJobObject(job.h, process.h)) {
        res.error = "cannot control " + program + " (Windows error " + std::to_string(GetLastError()) + ")";
        TerminateProcess(process.h, 1);
        return res;
    }
    ResumeThread(thread.h);
    write_end.close();
    res.started = true;

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    char buf[8192];
    auto drain = [&] {
        DWORD available = 0;
        while (PeekNamedPipe(read_end.h, nullptr, 0, nullptr, &available, nullptr) && available > 0) {
            DWORD got = 0;
            if (!ReadFile(read_end.h, buf, std::min<DWORD>(available, sizeof(buf)), &got, nullptr) || got == 0) break;
            append_output(res.output, buf, got);
        }
    };
    while (true) {
        const DWORD wait = WaitForSingleObject(process.h, 10);
        drain();
        if (wait == WAIT_OBJECT_0) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            res.timed_out = true;
            TerminateJobObject(job.h, 1);
            WaitForSingleObject(process.h, 5000);
            drain();
            break;
        }
    }
    DWORD code = 0;
    GetExitCodeProcess(process.h, &code);
    res.exit_code = static_cast<int>(code);
    if (res.output.size() > kMaxOutput) res.output.erase(0, res.output.size() - kMaxOutput);
    return res;
}

#else

ProcessResult run_process(const std::string& program, const std::vector<std::string>& args, std::chrono::milliseconds timeout,
                          const std::filesystem::path& working_directory) {
    ProcessResult res;
    int out[2], fail[2];
    if (pipe(out) != 0) { res.error = "cannot create a pipe"; return res; }
    if (pipe(fail) != 0) { close(out[0]); close(out[1]); res.error = "cannot create a pipe"; return res; }
    fcntl(fail[1], F_SETFD, FD_CLOEXEC);
    std::vector<char*> argv{const_cast<char*>(program.c_str())};
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    const std::string dir = working_directory.string();
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0); // The group is what gets stopped on timeout
        const int nul = open("/dev/null", O_RDONLY);
        dup2(nul, 0);
        dup2(out[1], 1);
        dup2(out[1], 2);
        close(out[0]);
        close(out[1]);
        close(fail[0]);
        if (dir.empty() || chdir(dir.c_str()) == 0) execvp(argv[0], argv.data());
        const int e = errno;
        const ssize_t ignored = write(fail[1], &e, sizeof(e));
        (void)ignored;
        _exit(127);
    }
    close(out[1]);
    close(fail[1]);
    int child_errno = 0;
    const bool failed = pid < 0 || read(fail[0], &child_errno, sizeof(child_errno)) == static_cast<ssize_t>(sizeof(child_errno));
    close(fail[0]);
    if (failed) {
        close(out[0]);
        if (pid > 0) waitpid(pid, nullptr, 0);
        res.error = "cannot start " + program + ": " + std::strerror(pid < 0 ? errno : child_errno);
        return res;
    }
    res.started = true;
    fcntl(out[0], F_SETFL, O_NONBLOCK);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    char buf[8192];
    int status = 0;
    while (true) {
        pollfd p{out[0], POLLIN, 0};
        const bool readable = poll(&p, 1, 10) > 0;
        ssize_t n = 0;
        while ((n = read(out[0], buf, sizeof(buf))) > 0) append_output(res.output, buf, static_cast<std::size_t>(n));
        if (waitpid(pid, &status, WNOHANG) == pid) {
            while ((n = read(out[0], buf, sizeof(buf))) > 0) append_output(res.output, buf, static_cast<std::size_t>(n));
            kill(-pid, SIGKILL); // Whatever it left running, as the job does on Windows
            break;
        }
        if (readable && n == 0) usleep(10000); // Closed its output but still runs
        if (std::chrono::steady_clock::now() >= deadline) {
            res.timed_out = true;
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
            break;
        }
    }
    close(out[0]);
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    if (res.output.size() > kMaxOutput) res.output.erase(0, res.output.size() - kMaxOutput);
    return res;
}

#endif

TemporaryDirectory::TemporaryDirectory(const std::string& prefix) {
    static std::atomic<uint32_t> counter{0};
    std::random_device rd;
    const auto base = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 64; ++attempt) {
        const auto candidate = base / path_from_utf8(prefix + "_" + std::to_string(rd()) + "_" + std::to_string(counter++));
        if (std::filesystem::create_directory(candidate)) {
            path_ = candidate;
            return;
        }
    }
    throw std::runtime_error("cannot create a temporary folder in " + path_to_utf8(base));
}

TemporaryDirectory::~TemporaryDirectory() {
    std::error_code ec;
    if (!path_.empty()) std::filesystem::remove_all(path_, ec);
}

} // namespace sx
