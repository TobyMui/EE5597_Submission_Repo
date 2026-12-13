"""Control field-video clips from a phone over a local WebSocket.

Install: python -m pip install aiohttp
Run:     python scripts/field_video_control.py
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import WSMsgType, web


PAGE = Path(__file__).with_name("field_video_control.html")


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


def snapshot(state: dict) -> dict:
    return {
        "type": "status",
        "phase": state["phase"],
        "desired_recording": state["desired_recording"],
        "pause_immediately": state["pause_immediately"],
        "current_clip": state["current_clip"],
        "last_clip": state["last_clip"],
        "clip_count": state["clip_count"],
        "error": state["error"],
    }


async def publish(app: web.Application) -> None:
    message = json.dumps(snapshot(app["state"]))
    for ws in tuple(app["clients"]):
        try:
            await ws.send_str(message)
        except ConnectionError:
            app["clients"].discard(ws)


async def index(_request: web.Request) -> web.Response:
    return web.Response(text=PAGE.read_text(encoding="utf-8"), content_type="text/html")


async def websocket(request: web.Request) -> web.WebSocketResponse:
    origin = request.headers.get("Origin")
    if origin and origin != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(heartbeat=15)
    await ws.prepare(request)
    app = request.app
    app["clients"].add(ws)
    await ws.send_json(snapshot(app["state"]))
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                command = json.loads(msg.data).get("type")
            except (ValueError, AttributeError):
                continue
            state = app["state"]
            if command == "start":
                state["desired_recording"] = True
                state["error"] = None
                task = state["task"]
                if task is None or task.done():
                    state["phase"] = "starting"
                    state["task"] = asyncio.create_task(record_loop(app))
                await publish(app)
            elif command == "pause":
                state["desired_recording"] = False
                if state["current_clip"] is not None:
                    state["phase"] = "finishing clip"
                    if state["pause_immediately"]:
                        state["clip_stop"].set()
                else:
                    state["phase"] = "paused"
                await publish(app)
    finally:
        app["clients"].discard(ws)
    return ws


async def preview(request: web.Request) -> web.Response:
    try:
        frame = request.app["preview_path"].read_bytes()
    except FileNotFoundError:
        raise web.HTTPNotFound(headers={"Cache-Control": "no-store"})
    return web.Response(body=frame, content_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


async def stop_on_pause(stop: asyncio.Event, stdin: asyncio.StreamWriter, command: bytes) -> None:
    await stop.wait()
    with suppress(ConnectionError):
        stdin.write(command)
        await stdin.drain()


async def capture_clip(
    args: argparse.Namespace, output: Path, preview_path: Path, stop: asyncio.Event
) -> bool:
    if stop.is_set():
        return False

    usb_pause = args.pause_immediately and args.camera == "usb"
    ffmpeg = ["ffmpeg", "-stdin" if usb_pause else "-nostdin",
              "-hide_banner", "-loglevel", "warning"]
    bitrate = str(args.bitrate_mbps * 1_000_000)
    camera = None
    stream = None
    pause_task = None
    duration = []
    try:
        if args.camera == "csi":
            sensor_options = [] if args.no_hdr else ["--hdr", "sensor", "--mode", "2304:1296:10:P"]
            # Share the encoded camera stream between the MP4 and preview outputs.
            read_fd, write_fd = os.pipe()
            stream = os.fdopen(read_fd, "rb")
            keypress = ["--keypress"] if args.pause_immediately else []
            with os.fdopen(write_fd, "wb") as sender:
                camera = await asyncio.create_subprocess_exec(
                    "rpicam-vid", "--nopreview", "--timeout", str(args.clip_seconds * 1000),
                    "--autofocus-mode", "manual", "--lens-position", "0.0",
                    "--shutter", str(args.shutter_us),
                    *sensor_options,
                    "--width", str(args.width), "--height", str(args.height),
                    "--framerate", str(args.fps), "--codec", "libav",
                    "--bitrate", bitrate,
                    "--libav-format", "mpegts", "--output", "-", *keypress,
                    stdin=subprocess.PIPE if keypress else None, stdout=sender)
            ffmpeg += ["-analyzeduration", "100000", "-probesize", "65536",
                       "-f", "mpegts", "-i", "pipe:0"]
            encoder = ["-c:v", "copy"]
        else:
            ffmpeg += ["-f", "v4l2", "-framerate", str(args.fps), "-video_size",
                       f"{args.width}x{args.height}", "-i", args.usb_device]
            encoder = ["-c:v", "libx264", "-preset", "veryfast",
                       "-b:v", bitrate, "-pix_fmt", "yuv420p"]
            duration = ["-t", str(args.clip_seconds)]

        preview_path.unlink(missing_ok=True)
        ffmpeg += ["-map", "0:v:0", *duration, *encoder, str(output),
                   "-map", "0:v:0", *duration, "-vf", "fps=2,scale=480:-2",
                   "-threads", "1", "-f", "image2", "-update", "1",
                   "-atomic_writing", "1", str(preview_path)]
        writer = await asyncio.create_subprocess_exec(
            *ffmpeg, stdin=subprocess.PIPE if usb_pause else stream)
        if stream:
            stream.close()
        if args.pause_immediately:
            # Close the CSI stream at its source so FFmpeg can drain it and write the MP4 trailer.
            stop_process, command = (camera, b"x\n") if camera else (writer, b"q\n")
            pause_task = asyncio.create_task(stop_on_pause(stop, stop_process.stdin, command))
        if await writer.wait():
            # A pause during CSI startup can close the pipe before there is video to save.
            if camera and stop.is_set() and not output.exists() and await camera.wait() == 0:
                return False
            raise RuntimeError("Video capture failed; check the recorder journal")
        if camera and await camera.wait():
            raise RuntimeError("Pi camera failed; check the recorder journal")
        return True
    finally:
        if pause_task:
            pause_task.cancel()
            with suppress(asyncio.CancelledError):
                await pause_task
        if stream:
            stream.close()
        if camera and camera.returncode is None:
            try:
                camera.terminate()
            except ProcessLookupError:
                pass
            await camera.wait()


async def record_loop(app: web.Application) -> None:
    state = app["state"]
    args = app["config"]
    output_dir = args.output_dir.expanduser()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        while state["desired_recording"]:
            free_mb = shutil.disk_usage(output_dir).free // (1024 * 1024)
            if free_mb < args.min_free_mb:
                raise RuntimeError(f"Only {free_mb} MB free; need {args.min_free_mb} MB")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            output = output_dir / f"clip_{stamp}_{time.time_ns() % 1_000_000_000:09d}.mp4"
            if output.exists():
                raise RuntimeError(f"Refusing to overwrite {output}")
            stop = asyncio.Event()
            state["clip_stop"] = stop
            state["current_clip"] = output.name
            state["phase"] = "recording"
            await publish(app)
            print(f"Starting {output}", flush=True)
            if await capture_clip(args, output, app["preview_path"], stop):
                state["last_clip"] = output.name
                state["clip_count"] += 1
                print(f"Finished {output}", flush=True)
            state["current_clip"] = None
            await publish(app)
        state["phase"] = "paused"
    except Exception as exc:
        state["desired_recording"] = False
        state["phase"] = "error"
        state["error"] = str(exc)
        print(f"Recording error: {exc}", flush=True)
    finally:
        app["preview_path"].unlink(missing_ok=True)
        state["current_clip"] = None
        state["task"] = None
        await publish(app)


async def shutdown(app: web.Application) -> None:
    state = app["state"]
    state["desired_recording"] = False
    network_task = state["network_task"]
    if network_task:
        network_task.cancel()
        try:
            await network_task
        except asyncio.CancelledError:
            pass
    task = state["task"]
    if task and not task.done():
        print("Waiting for current clip to finish before exit...", flush=True)
        await task


async def monitor_network(app: web.Application) -> None:
    previous = None
    while True:
        urls = phone_urls(app["config"].port)
        if urls != previous:
            if urls:
                print("Available URLs (use wlan0 for the iPhone hotspot):", flush=True)
                for url in urls:
                    print(f"  {url}", flush=True)
            else:
                print("Waiting for a network address; the recorder is still ready.", flush=True)
            previous = urls
        await asyncio.sleep(5)


async def start_network_monitor(app: web.Application) -> None:
    app["state"]["network_task"] = asyncio.create_task(monitor_network(app))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--camera", choices=("csi", "usb"), default="csi")
    parser.add_argument("--usb-device", default="/dev/video0")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "Videos" / "pothole")
    parser.add_argument("--clip-seconds", type=int, default=60)
    parser.add_argument("--pause-immediately", action="store_true",
                        help="End and save the active clip when Pause is pressed")
    parser.add_argument("--min-free-mb", type=int, default=2048)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--no-hdr", action="store_true",
                        help="Disable CSI sensor HDR and allow automatic sensor mode selection")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--shutter-us", type=int, default=1000,
                        help="CSI exposure time in microseconds (default: 1000, 0 for auto)")
    parser.add_argument("--bitrate-mbps", type=int, default=16,
                        help="Target video bitrate in Mbps (default: 16)")
    args = parser.parse_args()
    if min(args.clip_seconds, args.min_free_mb, args.width, args.height, args.fps) < 1:
        parser.error("clip length, free-space limit, width, height, and fps must be positive")
    if args.bitrate_mbps < 1:
        parser.error("--bitrate-mbps must be positive")
    if args.shutter_us < 0:
        parser.error("--shutter-us must be nonnegative")

    app = web.Application()
    app["clients"] = set()
    app["config"] = args
    app["state"] = {
        "phase": "paused", "desired_recording": False, "current_clip": None,
        "last_clip": None, "clip_count": 0, "error": None, "task": None,
        "network_task": None, "pause_immediately": args.pause_immediately, "clip_stop": None,
    }
    app.add_routes([web.get("/", index), web.get("/ws", websocket), web.get("/preview.jpg", preview)])
    app.on_startup.append(start_network_monitor)
    app.on_cleanup.append(shutdown)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        app["preview_path"] = Path(directory) / "preview.jpg"
        web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
