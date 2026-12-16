// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#pragma once
#include "garudascope/garudascope.h"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Reads raw planar YUV and YUV4MPEG2, from a file or from standard input ("-").
class VideoInput {
public:
    ~VideoInput();
    VideoInput() = default;
    VideoInput(const VideoInput &) = delete;
    VideoInput &operator=(const VideoInput &) = delete;

    // For Y4M the header fills size, depth, chroma, and range when it states one.
    // Throws std::runtime_error with a readable message. Ordinary files are read ahead by
    // `readers` threads, because one thread can be slower than the analysis.
    void open(const std::string &path, bool y4m, gscope_config &config, unsigned readers);

    // The next picture, or null at the end of the stream. An incomplete last frame is
    // dropped. The picture has a release function: its memory is used again only after the
    // analysis has released it, so this object must outlive the analysis.
    const gscope_picture *read();
    size_t frame_bytes() const { return luma_bytes_ + 2 * chroma_bytes_; }
    double fps() const { return fps_; }       // 0 when unknown
    uint64_t frames() const { return frames_; } // 0 when unknown
    bool range_known() const { return range_known_; }

private:
    void parse_header(gscope_config &config);
    bool read_line(std::string &line, size_t limit);
    bool read_marker(); // of a Y4M frame; false at the end

    std::FILE *file_ = nullptr;
    bool y4m_ = false;
    size_t marker_bytes_ = 0; // of the last frame marker, with the line end
    double fps_ = 0.0;
    uint64_t frames_ = 0;
    bool range_known_ = false;
    size_t luma_bytes_ = 0, chroma_bytes_ = 0;
    ptrdiff_t luma_stride_ = 0, chroma_stride_ = 0;

    struct Buffer {
        VideoInput *owner;
        std::unique_ptr<uint8_t[]> data;
    };
    // A frame on its way from the file.
    struct Pending {
        enum { Reading, Ready, End } state = Reading;
        Buffer *buffer = nullptr;
        std::string error; // with End: why, empty at the end of the file
    };
    void read_ahead(std::FILE *file);
    Buffer *next_frame();
    Buffer *take_buffer();
    static void give_back(void *buffer);
    std::mutex mutex_; // pictures come back from the threads of the analysis
    std::vector<std::unique_ptr<Buffer>> buffers_;
    std::vector<Buffer *> free_;
    gscope_picture picture_{};

    std::mutex order_; // guards what follows
    std::condition_variable space_cv_, ready_cv_;
    std::deque<std::shared_ptr<Pending>> ahead_; // in the order of the file
    size_t ahead_limit_ = 0;
    uint64_t position_ = 0; // in the file, of the next frame
    bool stop_ = false;     // nothing more to read, or not wanted
    std::vector<std::FILE *> files_; // one for each reader
    std::vector<std::thread> readers_;
};
