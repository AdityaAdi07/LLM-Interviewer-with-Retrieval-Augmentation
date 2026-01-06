import http.server
import socketserver
import mimetypes
import os

PORT = 8080
# Serve from current directory
DIRECTORY = "."

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def guess_type(self, path):
        # Force correct mime type for .js to avoid "text/plain" error on Windows
        base, ext = os.path.splitext(path)
        if ext.lower() == '.js':
            return 'application/javascript'
        return super().guess_type(path)

# Ensure map is correct globally too
mimetypes.add_type('application/javascript', '.js')
mimetypes.add_type('text/css', '.css')

print(f"Starting custom server on http://localhost:{PORT}")
with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"Serving directory '{os.path.abspath(DIRECTORY)}'")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
