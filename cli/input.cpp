// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "input.h"

#include <filesystem>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

uint32_t number(const std::string &text, const char *what)
{
    if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("Y4M header: invalid ") + what + " '" + text + "'");
    return static_cast<uint32_t>(std::stoul(text));
}

// Colour tags: "420jpeg", "422p10", "mono12", ...
void parse_colour(const std::string &tag, gscope_config &config)
{
    std::string rest;
    if (tag.rfind("mono", 0) == 0) {
        config.chroma = GSCOPE_400;
        rest = tag.size() > 4 ? "p" + tag.substr(4) : "";
    } else {
        const std::string family = tag.substr(0, 3);
        if (family == "420")
            config.chroma = GSCOPE_420;
        else if (family == "422")
            config.chroma = GSCOPE_422;
        else if (family == "444")
            config.chroma = GSCOPE_444;
        else
            throw std::runtime_error("Y4M header: unsupported colour format '" + tag + "'");
        rest = tag.substr(3);
    }
    if (rest == "p10")
        config.bit_depth = 10;
    else if (rest == "p12")
        config.bit_depth = 12;
    else if (rest.empty() || rest == "jpeg" || rest == "mpeg2" || rest == "paldv")
        config.bit_depth = 8;
    else
        throw std::runtime_error("Y4M header: unsupported colour format '" + tag + "'");
}

bool seek(std::FILE *file, uint64_t position)
{
#ifdef _WIN32
    return _fseeki64(file, static_cast<long long>(position), SEEK_SET) == 0;
#else
    return fseeko(file, static_cast<off_t>(position), SEEK_SET) == 0;
#endif
}

} // namespace

VideoInput::~VideoInput()
{
    {
        std::lock_guard<std::mutex> lock(order_);
        stop_ = true;
    }
    space_cv_.notify_all();
    for (auto &t : readers_)
        t.join();
    for (std::FILE *f : files_)
        std::fclose(f);
    if (file_ && file_ != stdin)
        std::fclose(file_);
}

bool VideoInput::read_line(std::string &line, size_t limit)
{
    line.clear();
    for (int c = std::fgetc(file_); c != EOF; c = std::fgetc(file_)) {
        if (c == '\n')
            return true;
        if (line.size() >= limit)
            throw std::runtime_error("Y4M: line too long, the stream is damaged");
        line.push_back(static_cast<char>(c));
    }
    return false;
}

void VideoInput::parse_header(gscope_config &config)
{
    std::string line, word;
    if (!read_line(line, 4096) || line.rfind("YUV4MPEG2", 0) != 0)
        throw std::runtime_error("not a YUV4MPEG2 stream");
    config.width = config.height = 0;
    config.chroma = GSCOPE_420;
    config.bit_depth = 8;
    std::istringstream words(line.substr(9));
    while (words >> word) {
        const std::string value = word.substr(1);
        if (word[0] == 'W')
            config.width = number(value, "width");
        else if (word[0] == 'H')
            config.height = number(value, "height");
        else if (word[0] == 'C')
            parse_colour(value, config);
        else if (word[0] == 'F') {
            const size_t colon = value.find(':');
            const double den = colon == std::string::npos ? 0 : number(value.substr(colon + 1), "frame rate");
            if (den > 0)
                fps_ = number(value.substr(0, colon), "frame rate") / den;
        } else if (word == "XCOLORRANGE=FULL" || word == "XCOLORRANGE=LIMITED") {
            config.range = word.back() == 'L' ? GSCOPE_RANGE_FULL : GSCOPE_RANGE_LIMITED;
            range_known_ = true;
        }
    }
    if (!config.width || !config.height)
        throw std::runtime_error("Y4M header has no frame size");
}

void VideoInput::open(const std::string &path, bool y4m, gscope_config &config, unsigned readers)
{
    const bool pipe = path == "-" || path == "stdin";
    if (pipe) {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        file_ = stdin;
    } else {
        file_ = std::fopen(path.c_str(), "rb");
        if (!file_)
            throw std::runtime_error("cannot open '" + path + "'");
    }
    y4m_ = y4m;
    if (y4m_)
        parse_header(config);
    if (config.width < 16 || config.height < 16 || config.width > 16384 || config.height > 16384)
        throw std::runtime_error("frame size must be between 16x16 and 16384x16384");

    const size_t bytes = config.bit_depth > 8 ? 2 : 1;
    const size_t cw = config.chroma == GSCOPE_444 ? config.width : (config.width + 1) / 2;
    const size_t ch = config.chroma == GSCOPE_420 ? (config.height + 1) / 2 : config.height;
    luma_stride_ = static_cast<ptrdiff_t>(config.width * bytes);
    luma_bytes_ = config.width * bytes * config.height;
    if (config.chroma != GSCOPE_400) {
        chroma_stride_ = static_cast<ptrdiff_t>(cw * bytes);
        chroma_bytes_ = cw * bytes * ch;
    }
    if (!pipe) {
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (!error)
            frames_ = size / (frame_bytes() + (y4m_ ? 6 : 0));
    }
    std::error_code error;
    if (pipe || !std::filesystem::is_regular_file(path, error))
        return;
#ifdef _WIN32
    const long long start = _ftelli64(file_);
#else
    const off_t start = ftello(file_);
#endif
    if (start < 0)
        return;
    position_ = static_cast<uint64_t>(start);
    for (unsigned i = 0; i < readers; ++i)
        if (std::FILE *const f = std::fopen(path.c_str(), "rb")) {
            files_.push_back(f);
            std::setvbuf(f, nullptr, _IONBF, 0);
        }
    ahead_limit_ = files_.size() + 1;
    for (std::FILE *f : files_)
        readers_.emplace_back(&VideoInput::read_ahead, this, f);
}

bool VideoInput::read_marker()
{
    std::string line;
    if (!read_line(line, 4096))
        return false;
    marker_bytes_ = line.size() + 1;
    if (line.rfind("FRAME", 0) != 0)
        throw std::runtime_error("Y4M: frame marker missing, the stream is damaged");
    return true;
}

// The readers take turns at finding the next frame and then read it side by side.
void VideoInput::read_ahead(std::FILE *file)
{
    std::unique_lock<std::mutex> lock(order_);
    for (;;) {
        space_cv_.wait(lock, [&] { return stop_ || ahead_.size() < ahead_limit_; });
        if (stop_)
            return;
        const auto frame = std::make_shared<Pending>();
        ahead_.push_back(frame);
        bool whole = false;
        try {
            uint64_t start = position_;
            if (y4m_) {
                // The marker has at least 6 bytes and can carry parameters.
                if (!seek(file_, start))
                    throw std::runtime_error("read error");
                whole = read_marker();
                if (std::ferror(file_))
                    throw std::runtime_error("read error");
                start = position_ + marker_bytes_;
            } else {
                whole = true;
            }
            position_ = start + frame_bytes();
            if (whole) {
                lock.unlock();
                try {
                    frame->buffer = take_buffer();
                    whole = seek(file, start) && std::fread(frame->buffer->data.get(), 1, frame_bytes(), file) == frame_bytes();
                } catch (...) {
                    lock.lock();
                    throw;
                }
                lock.lock();
                if (!whole && std::ferror(file))
                    throw std::runtime_error("read error");
            }
        } catch (const std::exception &e) {
            whole = false;
            frame->error = e.what();
        }
        frame->state = whole ? Pending::Ready : Pending::End;
        stop_ |= !whole;
        ready_cv_.notify_one();
        if (stop_)
            space_cv_.notify_all();
    }
}

VideoInput::Buffer *VideoInput::next_frame()
{
    std::unique_lock<std::mutex> lock(order_);
    ready_cv_.wait(lock, [&] { return !ahead_.empty() && ahead_.front()->state != Pending::Reading; });
    const Pending &frame = *ahead_.front();
    if (frame.state == Pending::End) { // stays in the queue, so that asking again gives the same
        if (!frame.error.empty())
            throw std::runtime_error(frame.error);
        return nullptr;
    }
    Buffer *const buffer = frame.buffer;
    ahead_.pop_front();
    space_cv_.notify_one();
    return buffer;
}

VideoInput::Buffer *VideoInput::take_buffer()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_.empty()) {
        buffers_.push_back(std::make_unique<Buffer>(Buffer{this, std::unique_ptr<uint8_t[]>(new uint8_t[frame_bytes()])}));
        free_.reserve(buffers_.size()); // so that give_back() cannot fail
        return buffers_.back().get();
    }
    Buffer *const b = free_.back();
    free_.pop_back();
    return b;
}

void VideoInput::give_back(void *buffer)
{
    auto *const b = static_cast<Buffer *>(buffer);
    std::lock_guard<std::mutex> lock(b->owner->mutex_);
    b->owner->free_.push_back(b);
}

const gscope_picture *VideoInput::read()
{
    Buffer *buffer;
    if (!readers_.empty()) {
        buffer = next_frame();
        if (!buffer)
            return nullptr;
    } else {
        if (y4m_ && !read_marker())
            return nullptr;
        buffer = take_buffer();
        if (std::fread(buffer->data.get(), 1, frame_bytes(), file_) != frame_bytes()) {
            give_back(buffer);
            if (std::ferror(file_))
                throw std::runtime_error("read error");
            return nullptr;
        }
    }
    const uint8_t *const data = buffer->data.get();
    picture_ = {};
    picture_.plane[0] = data;
    picture_.stride[0] = luma_stride_;
    for (int i = 1; chroma_bytes_ && i < 3; ++i) {
        picture_.plane[i] = data + luma_bytes_ + (i - 1) * chroma_bytes_;
        picture_.stride[i] = chroma_stride_;
    }
    picture_.user = buffer;
    picture_.release = give_back;
    return &picture_;
}
