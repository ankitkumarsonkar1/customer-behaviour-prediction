"""Local server for the dashboard. Run:  python run.py"""
import http.server, socketserver, webbrowser, os, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
Handler = http.server.SimpleHTTPRequestHandler

for port in range(8000, 8011):
    try:
        httpd = socketserver.TCPServer(("127.0.0.1", port), Handler)
        break
    except OSError:
        continue
else:
    sys.exit("Ports 8000-8010 are busy. Close other servers and try again.")

url = f"http://localhost:{port}/index.html"
print(f"\nDashboard running at {url}\nPress Ctrl+C to stop.\n")
webbrowser.open(url)
try:
    httpd.serve_forever()
except KeyboardInterrupt:
    print("\nStopped.")
