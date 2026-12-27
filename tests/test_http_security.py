from __future__ import annotations

import http.client
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
import socket
from unittest.mock import patch

from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.server import OperationalHTTPServer


class HTTPSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        root = Path(self.tmp.name)
        config = OperationalConfig.from_paths(root/"data", root/"inbox", port=8787,
                                              max_file_bytes=1024, max_request_bytes=1024,
                                              stable_seconds=0)
        self.router = OperationalRouter(config)
        note = config.inbox_dir/"task.txt"; note.write_text("#T HTTP task", encoding="utf-8")
        self.router.process_path(note)
        self.server = OperationalHTTPServer(("127.0.0.1", 0), self.router)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {"Host":"127.0.0.1"})
        response = connection.getresponse(); data = response.read(); connection.close()
        return response, data

    def raw(self, data, *, shutdown=False):
        sock=socket.create_connection(("127.0.0.1",self.server.server_port),timeout=6)
        sock.sendall(data)
        if shutdown: sock.shutdown(socket.SHUT_WR)
        received=b""
        while True:
            chunk=sock.recv(8192)
            if not chunk: break
            received+=chunk
        sock.close(); return received

    def test_defensive_headers_and_planner_download(self):
        response, data = self.request("GET", "/api/exports/planner-v2")
        self.assertEqual(response.status, 200); self.assertIn(b'"version": 2', data)
        for name in ("Content-Security-Policy","X-Content-Type-Options","X-Frame-Options",
                     "Referrer-Policy","Permissions-Policy","Cache-Control"):
            self.assertTrue(response.getheader(name), name)

    def test_capture_retry_endpoint_reports_unsafe_existing_objects(self):
        capture_id = self.router.store.recent_captures()[0]["id"]
        response, data = self.request(
            "POST", f"/api/captures/{capture_id}/retry", b"{}",
            {"Host":"127.0.0.1", "Content-Type":"application/json"},
        )
        self.assertEqual(response.status, 409)
        self.assertIn(b"objects already exist", data)

    def test_capture_image_serves_only_verified_managed_bytes(self):
        capture = self.router.store.recent_captures()[0]
        source = Path(capture["managed_path"])
        expected = source.read_bytes()

        response, data = self.request("GET", f"/api/captures/{capture['id']}/image")
        self.assertEqual(response.status, 200)
        self.assertEqual(data, expected)
        self.assertEqual(int(response.getheader("Content-Length")), len(expected))
        self.assertEqual(response.getheader("Content-Type"), "text/plain")

        response, data = self.request("HEAD", f"/api/captures/{capture['id']}/image")
        self.assertEqual(response.status, 200)
        self.assertEqual(data, b"")
        self.assertEqual(int(response.getheader("Content-Length")), len(expected))

    def test_capture_image_rejects_checksum_tamper_without_leaking_bytes_or_paths(self):
        capture = self.router.store.recent_captures()[0]
        source = Path(capture["managed_path"])
        private_bytes = b"private-tampered-capture"
        source.write_bytes(private_bytes)

        response, data = self.request("GET", f"/api/captures/{capture['id']}/image")
        self.assertEqual(response.status, 409)
        self.assertIn(b"checksum", data)
        self.assertNotIn(private_bytes, data)
        self.assertNotIn(str(source).encode("utf-8"), data)

    def test_capture_image_rejects_oversize_before_serving_private_bytes(self):
        capture = self.router.store.recent_captures()[0]
        source = Path(capture["managed_path"])
        private_bytes = b"x" * (self.router.config.max_file_bytes + 1)
        source.write_bytes(private_bytes)

        response, data = self.request("GET", f"/api/captures/{capture['id']}/image")
        self.assertEqual(response.status, 413)
        self.assertIn(b"size limit", data)
        self.assertNotIn(private_bytes, data)
        self.assertNotIn(str(source).encode("utf-8"), data)

    def test_capture_image_rejects_mutation_during_bounded_read(self):
        capture = self.router.store.recent_captures()[0]
        source = Path(capture["managed_path"])
        real_read = os.read
        changed = False

        def mutate_after_read(descriptor, count):
            nonlocal changed
            chunk = real_read(descriptor, count)
            if chunk and not changed:
                changed = True
                current = source.stat()
                os.utime(
                    source,
                    ns=(current.st_atime_ns, current.st_mtime_ns + 2_000_000_000),
                )
            return chunk

        with patch("note_router.operational.server.os.read", side_effect=mutate_after_read):
            response, data = self.request("GET", f"/api/captures/{capture['id']}/image")
        self.assertTrue(changed)
        self.assertEqual(response.status, 409)
        self.assertIn(b"changed", data)
        self.assertNotIn(str(source).encode("utf-8"), data)

    def test_capture_image_rejects_link_or_reparse_managed_source_when_available(self):
        capture = self.router.store.recent_captures()[0]
        source = Path(capture["managed_path"])
        original = source.read_bytes()
        target = source.with_name("private-link-target.txt")
        target.write_bytes(original)
        source.unlink()
        try:
            source.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"File symlinks are unavailable: {exc.__class__.__name__}")

        response, data = self.request("GET", f"/api/captures/{capture['id']}/image")
        self.assertEqual(response.status, 409)
        self.assertIn(b"safety", data)
        self.assertNotIn(original, data)
        self.assertNotIn(str(source).encode("utf-8"), data)

    def test_rejects_host_origin_content_type_size_and_unknown_methods(self):
        self.assertEqual(self.request("GET", "/", headers={"Host":"evil.example"})[0].status, 421)
        headers = {"Host":"127.0.0.1","Origin":"https://evil.example","Content-Type":"application/json"}
        self.assertEqual(self.request("POST", "/api/scan", b"{}", headers)[0].status, 403)
        self.assertEqual(self.request("POST", "/api/scan", b"{}", {"Host":"127.0.0.1","Content-Type":"text/plain"})[0].status, 400)
        self.assertEqual(self.request("POST", "/api/scan", b"x"*1025, {"Host":"127.0.0.1","Content-Type":"application/json"})[0].status, 413)
        method_response = self.request("PUT", "/api/scan", b"{}", {"Host":"127.0.0.1"})[0]
        self.assertEqual(method_response.status, 405)
        self.assertEqual(method_response.getheader("Allow"), "GET, HEAD, POST")
        self.assertEqual(self.request("GET", "/missing")[0].status, 404)

    def test_malformed_body_closes_persistent_connection_and_rejects_transfer_encoding(self):
        sock=socket.create_connection(("127.0.0.1",self.server.server_port),timeout=5)
        request=(b"POST /api/scan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\n"
                 b"Content-Length: 4\r\nConnection: keep-alive\r\n\r\nBAD!"
                 b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        sock.sendall(request); data=b""
        while True:
            chunk=sock.recv(4096)
            if not chunk:break
            data+=chunk
        sock.close()
        self.assertEqual(data.count(b"HTTP/1.1"),1)
        chunked=socket.create_connection(("127.0.0.1",self.server.server_port),timeout=5)
        chunked.sendall(b"POST /api/scan HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n0\r\n\r\n")
        chunked_response=chunked.recv(4096); chunked.close()
        self.assertIn(b" 400 ",chunked_response)
        response,_=self.request("POST","/api/scan",b"[]",{"Host":"127.0.0.1","Content-Type":"application/json"})
        self.assertEqual(response.status,400)
        response,_=self.request("POST","/api/scan",b"\xff",{"Host":"127.0.0.1","Content-Type":"application/json"})
        self.assertEqual(response.status,400)

    def test_invalid_lengths_close_connection_without_request_smuggling(self):
        cases = [
            b"Content-Length: -1\r\n",
            b"Content-Length: nope\r\n",
            b"Content-Length: 2\r\nContent-Length: 3\r\n",
        ]
        for framing in cases:
            with self.subTest(framing=framing):
                sock=socket.create_connection(("127.0.0.1",self.server.server_port),timeout=5)
                sock.sendall(b"POST /api/scan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" + framing +
                             b"Connection: keep-alive\r\n\r\n{}GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                data=b""
                while True:
                    chunk=sock.recv(4096)
                    if not chunk: break
                    data+=chunk
                sock.close()
                self.assertEqual(data.count(b"HTTP/1.1"),1)
                self.assertIn(b"Connection: close",data)

    def test_central_gate_rejects_body_methods_unknown_and_duplicate_host(self):
        second=b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        requests=[
            b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1\r\n\r\nx"+second,
            b"HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1\r\n\r\nx"+second,
            b"PROPFIND / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1\r\n\r\nx"+second,
            b"WAT / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"+second,
            b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n"+second,
        ]
        for request in requests:
            with self.subTest(request=request[:12]):
                response=self.raw(request)
                self.assertLessEqual(response.count(b"HTTP/1.1"),1)
                self.assertIn(b"Connection: close",response)
        for method in (b"PUT",b"PATCH",b"DELETE",b"OPTIONS",b"TRACE",b"CONNECT"):
            response=self.raw(method+b" / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1\r\n\r\nx"+second)
            self.assertEqual(response.count(b"HTTP/1.1"),1)
            self.assertIn(b"Allow: GET, HEAD, POST",response)

    def test_valid_keepalive_get_and_post_can_be_followed_by_get(self):
        get=(b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
             b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        self.assertEqual(self.raw(get).count(b"HTTP/1.1 200"),2)
        post=(b"POST /api/reload-rules HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"Content-Length: 2\r\n\r\n{}GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        self.assertEqual(self.raw(post).count(b"HTTP/1.1 200"),2)

    def test_incomplete_body_times_out_and_yields_at_most_one_response(self):
        request=(b"POST /api/scan HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                 b"Content-Length: 10\r\n\r\n{}")
        response=self.raw(request)
        self.assertLessEqual(response.count(b"HTTP/1.1"),1)
        self.assertIn(b"Connection: close",response)
