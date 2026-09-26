#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <arpa/inet.h>
#include <net/if.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/socket.h>

#include "unitree/idl/go2/AudioData_.hpp"
#include "unitree/robot/channel/channel_factory.hpp"
#include "unitree/robot/channel/channel_subscriber.hpp"

// 把 Go2 机载麦 PCM 打到 stdout（16-bit little-endian）。
// 日志只走 stderr，方便 listen_voice.py --source go2 直接管道。
//
//   ./go2_mic_dump <网口名>           # DDS rt/audio_msg + UDP 组播都听
//   ./go2_mic_dump <网口名> dds
//   ./go2_mic_dump <网口名> udp
#define TOPIC_AUDIO "rt/audio_msg"
#define GROUP_IP "239.168.123.161"
#define GROUP_PORT 5555

static std::atomic<bool> g_run{true};
static std::atomic<uint64_t> g_dds_msg{0};
static std::atomic<uint64_t> g_dds_bytes{0};
static std::atomic<uint64_t> g_udp_bytes{0};

static void on_sig(int) { g_run = false; }

static std::string iface_ipv4(const std::string &iface)
{
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0)
        return "";
    ifreq ifr{};
    std::snprintf(ifr.ifr_name, IFNAMSIZ, "%s", iface.c_str());
    if (ioctl(fd, SIOCGIFADDR, &ifr) < 0)
    {
        close(fd);
        return "";
    }
    close(fd);
    auto *addr = reinterpret_cast<sockaddr_in *>(&ifr.ifr_addr);
    char buf[INET_ADDRSTRLEN]{};
    inet_ntop(AF_INET, &addr->sin_addr, buf, sizeof(buf));
    return buf;
}

static void write_pcm(const uint8_t *p, size_t n)
{
    if (!p || n == 0)
        return;
    fwrite(p, 1, n, stdout);
    fflush(stdout);
}

static void audio_handler(const void *msg)
{
    auto *m = static_cast<const unitree_go::msg::dds_::AudioData_ *>(msg);
    const auto &d = m->data();
    g_dds_msg.fetch_add(1, std::memory_order_relaxed);
    if (!d.empty())
    {
        g_dds_bytes.fetch_add(d.size(), std::memory_order_relaxed);
        write_pcm(d.data(), d.size());
    }
}

static int run_udp(const std::string &iface)
{
    std::string ip = iface_ipv4(iface);
    if (ip.empty())
    {
        std::fprintf(stderr, "go2_mic_dump: 网口 %s 没有 IPv4（需要 192.168.123.x）\n", iface.c_str());
        return 2;
    }
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0)
    {
        std::perror("socket");
        return 2;
    }
    int reuse = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_port = htons(GROUP_PORT);
    local.sin_addr.s_addr = INADDR_ANY;
    if (bind(sock, reinterpret_cast<sockaddr *>(&local), sizeof(local)) < 0)
    {
        std::perror("bind");
        close(sock);
        return 2;
    }
    ip_mreq mreq{};
    inet_pton(AF_INET, GROUP_IP, &mreq.imr_multiaddr);
    mreq.imr_interface.s_addr = inet_addr(ip.c_str());
    if (setsockopt(sock, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mreq, sizeof(mreq)) < 0)
    {
        std::perror("IP_ADD_MEMBERSHIP");
        close(sock);
        return 2;
    }
    timeval tv{};
    tv.tv_sec = 1;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::fprintf(stderr, "go2_mic_dump: UDP %s:%d via %s (%s)\n", GROUP_IP, GROUP_PORT, iface.c_str(), ip.c_str());
    char buf[4096];
    while (g_run)
    {
        ssize_t n = recvfrom(sock, buf, sizeof(buf), 0, nullptr, nullptr);
        if (n > 0)
        {
            g_udp_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
            write_pcm(reinterpret_cast<uint8_t *>(buf), static_cast<size_t>(n));
        }
    }
    close(sock);
    return 0;
}

int main(int argc, char const *argv[])
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <ethernet_iface> [auto|dds|udp]\n", argv[0]);
        std::fprintf(stderr, "example: %s enp2s0\n", argv[0]);
        return 2;
    }
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::string iface = argv[1];
    std::string mode = (argc >= 3) ? argv[2] : "auto";

    if (mode == "udp")
        return run_udp(iface);

    unitree::robot::ChannelFactory::Instance()->Init(0, iface.c_str());
    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::AudioData_> sub(TOPIC_AUDIO);
    sub.InitChannel(audio_handler);
    std::fprintf(stderr, "go2_mic_dump: DDS %s on %s\n", TOPIC_AUDIO, iface.c_str());

    if (mode == "auto")
    {
        std::thread udp_th([&]() { run_udp(iface); });
        udp_th.detach();
    }

    while (g_run)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        std::fprintf(stderr,
                     "go2_mic_dump: dds_msg=%llu dds_bytes=%llu udp_bytes=%llu "
                     "(0 字节通常表示消费级 Go2 没有机载麦)\n",
                     static_cast<unsigned long long>(g_dds_msg.load()),
                     static_cast<unsigned long long>(g_dds_bytes.load()),
                     static_cast<unsigned long long>(g_udp_bytes.load()));
    }
    return 0;
}
