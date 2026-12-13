#!/usr/bin/env python3
"""The clip server: a folder of dashcam clips over HTTP, with byte ranges.

    python3 mac/serve-clips.py <CLIP_DIR> [PORT]

python3 -m http.server answers no Range header, and a dashcam MP4 keeps its
index (the moov box) at the end of the file, so a player has to read the tail
before it can decode the head. With ranges the Jetson plays a clip straight off
this server at play speed, and a dropped connection resumes at its byte offset.

The directory listing is http.server's own HTML, so anything that walks the old
server's listing walks this one. Standard library only, Python 3.7 or later
(macOS ships 3.7 in /usr/bin/python3 on older releases).
"""
import argparse
import http.server
import os
import re
import sys
from functools import partial

CHUNK = 256 * 1024
RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_range(header, size):
    """One byte range against a file of size bytes.

    Returns (start, end) inclusive, None for no usable range (serve the whole
    file: no header, a malformed one, or several ranges), or "unsatisfiable"."""
    if not header:
        return None
    m = RANGE.match(header.strip())
    if not m:
        return None
    first, last = m.groups()
    if first == "" and last == "":
        return None
    if first == "":                      # bytes=-N: the last N bytes
        n = int(last)
        if n == 0:
            return "unsatisfiable"
        return max(0, size - n), size - 1
    start = int(first)
    end = size - 1 if last == "" else min(int(last), size - 1)
    if start >= size or end < start:
        return "unsatisfiable"
    return start, end


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    # HTTP/1.0, one request per connection: a player opens a new one for each seek (three or four a clip),
    # and no reader is left to reuse a connection the server has already given up on
    protocol_version = "HTTP/1.0"

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()   # the listing, or a redirect to the trailing slash
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        try:
            fs = os.fstat(f.fileno())
            size = fs.st_size
            r = parse_range(self.headers.get("Range"), size)
            if r == "unsatisfiable":
                f.close()
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % size)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if r is None:
                start, end = 0, size - 1
                self.send_response(200)
            else:
                start, end = r
                self.send_response(206)
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            f.seek(start)
            self._left = end - start + 1
            return f
        except Exception:
            f.close()
            raise

    def copyfile(self, source, outputfile):
        left = getattr(self, "_left", None)
        if left is None:                 # the directory listing
            return super().copyfile(source, outputfile)
        try:
            while left > 0:
                buf = source.read(min(CHUNK, left))
                if not buf:
                    break
                outputfile.write(buf)
                left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass                         # the player closed early (a tail read, a skip): not an error
        finally:
            self._left = None


def make_server(directory, port, bind="0.0.0.0"):
    handler = partial(RangeHandler, directory=directory)
    return http.server.ThreadingHTTPServer((bind, port), handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description="serve a folder of clips over HTTP with byte ranges")
    ap.add_argument("directory")
    ap.add_argument("port", nargs="?", type=int, default=8787)
    ap.add_argument("--bind", default="0.0.0.0")
    a = ap.parse_args(argv)
    srv = make_server(os.path.abspath(a.directory), a.port, a.bind)
    print("serving %s on %s:%d with byte ranges" % (a.directory, a.bind, a.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
