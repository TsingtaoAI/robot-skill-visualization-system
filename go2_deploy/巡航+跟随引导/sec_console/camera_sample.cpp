#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "unitree/robot/channel/channel_factory.hpp"
#include "unitree/robot/go2/video/video_client.hpp"

// Stream Go2 front-camera JPEGs to stdout as little-endian u32 length + bytes.
// Logs go to stderr so find_and_go can pipe the binary stream.
//
//   ./go2_cam_dump eth0        # stream until SIGPIPE/Ctrl+C
//   ./go2_cam_dump eth0 once   # one frame then exit
int main(int argc, char const *argv[])
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <ethernet_iface> [once]\n", argv[0]);
        std::fprintf(stderr, "example: %s eth0\n", argv[0]);
        return 2;
    }
    const char *iface = argv[1];
    const bool once = (argc >= 3 && std::strcmp(argv[2], "once") == 0);

    unitree::robot::ChannelFactory::Instance()->Init(0, iface);
    unitree::robot::go2::VideoClient client;
    client.SetTimeout(2.0f);
    client.Init();
    std::fprintf(stderr, "go2_cam_dump: videohub GetImageSample on %s\n", iface);

    int fails = 0;
    while (true)
    {
        std::vector<uint8_t> image;
        int32_t ret = client.GetImageSample(image);
        if (ret != 0 || image.empty())
        {
            fails++;
            std::fprintf(stderr, "go2_cam_dump: GetImageSample ret=%d size=%zu fail=%d\n",
                         ret, image.size(), fails);
            if (once)
                return 1;
            if (fails >= 8)
            {
                std::fprintf(stderr,
                             "go2_cam_dump: videohub 无图。确认狗开机，且不要把 video 服务关掉。\n");
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            continue;
        }
        fails = 0;
        uint32_t n = static_cast<uint32_t>(image.size());
        if (fwrite(&n, 4, 1, stdout) != 1)
            return 0;
        if (fwrite(image.data(), 1, n, stdout) != n)
            return 0;
        fflush(stdout);
        if (once)
        {
            std::fprintf(stderr, "go2_cam_dump: once jpeg=%u bytes\n", n);
            return 0;
        }
    }
}
