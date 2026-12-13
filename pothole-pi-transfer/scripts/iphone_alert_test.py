"""Serve a small WebSocket-to-iPhone sound reliability test.

Install: python -m pip install aiohttp
Run:     python scripts/iphone_alert_test.py
"""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from aiohttp import WSMsgType, web


PAGE = Path(__file__).with_name("iphone_alert_test.html")


def phone_urls(port: int) -> list[str]:
    """List local IPv4 URLs, with Wi-Fi first for an iPhone hotspot."""
    try:
        result = subprocess.run(
            ["ip", "-j", "-4", "addr", "show"],
            check=True, capture_output=True, text=True,
        )
        interfaces = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return []
    interfaces.sort(key=lambda item: (item.get("ifname") != "wlan0", item.get("ifname", "")))
    urls = []
    for interface in interfaces:
        name = interface.get("ifname", "")
        if name == "lo":
            continue
        for address in interface.get("addr_info", []):
            ip = address.get("local")
            if address.get("family") == "inet" and ip:
                urls.append(f"{name}: http://{ip}:{port}/")
    return urls


async def index(_request: web.Request) -> web.Response:
    return web.Response(text=PAGE.read_text(encoding="utf-8"), content_type="text/html")


async def websocket(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=15)
    await ws.prepare(request)
    clients = request.app["clients"]
    clients.add(ws)
    print(f"Phone connected; clients={len(clients)}", flush=True)
    try:
        if "detector_status" in request.app:
            await ws.send_json({"type": "detector_available"})
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                received_ms = time.time_ns() / 1_000_000
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if data.get("type") == "detector_status" and "detector_status" in request.app:
                    status = request.app["detector_status"]
                    last = status["last_prediction"]
                    await ws.send_json({"type": "detector_status", "message": status["message"],
                                        "age_s": None if last is None else time.monotonic() - last})
                    continue
                if data.get("type") == "sync":
                    await ws.send_json({
                        "type": "sync_reply",
                        "id": data.get("id"),
                        "pi_recv_ms": received_ms,
                        "pi_send_ms": time.time_ns() / 1_000_000,
                    })
                    continue
                if data.get("type") == "receipt":
                    sent_ns = request.app["state"]["sent_ns"].get(data.get("id"))
                    if sent_ns is None:
                        continue
                    rtt_ms = round((time.perf_counter_ns() - sent_ns) / 1_000_000, 2)
                    print(
                        f"Receipt id={data.get('id')} round_trip_ms={rtt_ms} "
                        f"visibility={data.get('visibility')}",
                        flush=True,
                    )
                    await ws.send_json({"type": "rtt", "id": data["id"], "round_trip_ms": rtt_ms})
    finally:
        clients.discard(ws)
        print(f"Phone disconnected; clients={len(clients)}", flush=True)
    return ws


async def broadcast(app: web.Application) -> int:
    state = app["state"]
    state["next_id"] += 1
    alert_id = state["next_id"]
    event = json.dumps({"type": "alert", "id": alert_id,
                        "sent_ms": time.time_ns() / 1_000_000})
    clients = tuple(app["clients"])
    if clients:
        sent_ns = state["sent_ns"]
        sent_ns[alert_id] = time.perf_counter_ns()
        if len(sent_ns) > 1000:
            del sent_ns[next(iter(sent_ns))]
        await asyncio.gather(*(ws.send_str(event) for ws in clients), return_exceptions=True)
    print(f"Alert id={alert_id} sent to {len(clients)} client(s)", flush=True)
    return alert_id


async def trigger(request: web.Request) -> web.Response:
    # Same-origin browser requests only. Intended for a trusted local network.
    origin = request.headers.get("Origin")
    if origin and origin != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden()
    alert_id = await broadcast(request.app)
    return web.json_response({"id": alert_id})


async def run_alerts(request: web.Request) -> web.Response:
    origin = request.headers.get("Origin")
    if origin and origin != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden()
    state = request.app["state"]
    task = state["periodic_task"]
    if task and not task.done():
        raise web.HTTPConflict(text="Timed run already in progress")
    app = request.app
    state["periodic_task"] = asyncio.create_task(periodic(app, app["interval"], app["count"]))
    return web.json_response({"count": app["count"], "interval": app["interval"]})


async def periodic(app: web.Application, interval: float, count: int) -> None:
    try:
        await asyncio.sleep(2)  # Let the phone page connect before the first alert.
        for index in range(count):
            await broadcast(app)
            if index + 1 < count:
                await asyncio.sleep(interval)
    except asyncio.CancelledError:
        pass


async def stop_periodic(app: web.Application) -> None:
    task = app["state"]["periodic_task"]
    if task:
        task.cancel()
        await task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Listen address")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--interval", type=float, default=5, help="Seconds between alerts in a timed run")
    parser.add_argument("--count", type=int, default=20, help="Number of automatic alerts")
    args = parser.parse_args()
    if args.interval < 0.5:
        parser.error("--interval must be at least 0.5 seconds")
    if args.count < 1:
        parser.error("--count must be positive")

    app = web.Application()
    app["clients"] = set()
    app["state"] = {"next_id": 0, "periodic_task": None, "sent_ns": {}}
    app["interval"] = args.interval
    app["count"] = args.count
    app.add_routes([web.get("/", index), web.get("/ws", websocket),
                    web.post("/trigger", trigger), web.post("/run", run_alerts)])
    app.on_cleanup.append(stop_periodic)
    urls = phone_urls(args.port)
    if urls:
        print("Available URLs (use wlan0 for the iPhone hotspot):", flush=True)
        for url in urls:
            print(f"  {url}", flush=True)
    else:
        print(f"Open http://<Pi-Wi-Fi-IP>:{args.port}/ on the iPhone", flush=True)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
