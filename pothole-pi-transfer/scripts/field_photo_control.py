"""Capture field photos from a phone over a local WebSocket."""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import WSMsgType, web

from field_video_control import monitor_network, preview


PAGE = Path(__file__).with_suffix(".html")


async def index(_request: web.Request) -> web.Response:
    return web.Response(text=PAGE.read_text(encoding="utf-8"), content_type="text/html")


def save_photo(frame: Path, output_dir: Path) -> str:
    jpeg = frame.read_bytes()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    with tempfile.NamedTemporaryFile(dir=output_dir, prefix=f"photo_{stamp}_",
                                     suffix=".tmp", delete=False) as staged:
        staging_path = Path(staged.name)
        output = staging_path.with_suffix(".jpg")
        try:
            staged.write(jpeg)
            staged.close()
            staging_path.replace(output)
        finally:
            staging_path.unlink(missing_ok=True)
    return output.name


def status(app: web.Application) -> dict:
    state = app["state"]
    return {"type": "status", "photo_count": state["photo_count"],
            "last_photo": state["last_photo"], "camera_error": state["camera_error"]}


async def publish(app: web.Application) -> None:
    message = status(app)
    for ws in tuple(app["clients"]):
        with suppress(ConnectionError):
            await ws.send_json(message)


async def websocket(request: web.Request) -> web.WebSocketResponse:
    origin = request.headers.get("Origin")
    if origin and origin != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(heartbeat=15)
    await ws.prepare(request)
    app = request.app
    app["clients"].add(ws)
    try:
        await ws.send_json(status(app))
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                command = json.loads(msg.data).get("type")
            except (ValueError, AttributeError):
                continue
            if command != "capture":
                continue
            state = app["state"]
            error = state["camera_error"]
            if not error:
                try:
                    name = save_photo(app["photo_frame_path"], app["config"].output_dir)
                except FileNotFoundError as exc:
                    error = ("Waiting for the camera's first frame."
                             if exc.filename == str(app["photo_frame_path"]) else str(exc))
                except OSError as exc:
                    error = str(exc)
                else:
                    state["photo_count"] += 1
                    state["last_photo"] = name
                    print(f"Saved {name}", flush=True)
                    await publish(app)
            await ws.send_json({"type": "capture_result", "error": error})
    finally:
        app["clients"].discard(ws)
    return ws


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=3)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()


async def camera_loop(app: web.Application) -> None:
    args = app["config"]
    processes = []
    stream = None
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    try:
        if args.camera == "csi":
            sensor_options = [] if args.no_hdr else ["--hdr", "sensor", "--mode", "2304:1296:10:P"]
            read_fd, write_fd = os.pipe()
            stream = os.fdopen(read_fd, "rb")
            with os.fdopen(write_fd, "wb") as sender:
                camera = await asyncio.create_subprocess_exec(
                    "rpicam-vid", "--nopreview", "--timeout", "0", "--flush",
                    "--autofocus-mode", "manual", "--lens-position", "0.0",
                    "--shutter", str(args.shutter_us),
                    *sensor_options,
                    "--width", str(args.width), "--height", str(args.height),
                    "--framerate", str(args.fps), "--codec", "mjpeg", "--quality", "90",
                    "--output", "-", stdout=sender)
                processes.append(camera)
            ffmpeg += ["-analyzeduration", "100000", "-probesize", "65536",
                       "-f", "mjpeg", "-framerate", str(args.fps), "-i", "pipe:0"]
            photo_encoder = ["-c:v", "copy"]
        else:
            ffmpeg += ["-f", "v4l2", "-framerate", str(args.fps), "-video_size",
                       f"{args.width}x{args.height}", "-i", args.usb_device]
            photo_encoder = ["-c:v", "mjpeg", "-q:v", "2", "-threads", "1"]

        # Replace each JPEG atomically so saves and preview requests see complete frames.
        jpeg_output = ["-f", "image2", "-update", "1", "-atomic_writing", "1"]
        writer = await asyncio.create_subprocess_exec(
            *ffmpeg, "-map", "0:v:0", *photo_encoder, *jpeg_output, str(app["photo_frame_path"]),
            "-map", "0:v:0", "-vf", "fps=2,scale=480:-2", "-threads", "1",
            *jpeg_output, str(app["preview_path"]), stdin=stream)
        processes.append(writer)
        if stream:
            stream.close()
        await writer.wait()
        raise RuntimeError("Camera stream ended. Check the console and restart the photo controller.")
    except (OSError, RuntimeError) as exc:
        app["state"]["camera_error"] = str(exc)
        print(f"Camera error: {exc}", flush=True)
        await publish(app)
    finally:
        if stream:
            stream.close()
        await asyncio.gather(*(stop_process(process) for process in processes))


async def run_background_tasks(app: web.Application):
    tasks = [asyncio.create_task(camera_loop(app)), asyncio.create_task(monitor_network(app))]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--camera", choices=("csi", "usb"), default="csi")
    parser.add_argument("--usb-device", default="/dev/video0")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "Pictures" / "pothole")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--no-hdr", action="store_true",
                        help="Disable CSI sensor HDR and allow automatic sensor mode selection")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--shutter-us", type=int, default=1000,
                        help="CSI exposure time in microseconds (default: 1000, 0 for auto)")
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) < 1:
        parser.error("width, height, and fps must be positive")
    if args.shutter_us < 0:
        parser.error("--shutter-us must be nonnegative")
    args.output_dir = args.output_dir.expanduser()

    app = web.Application()
    app["clients"] = set()
    app["config"] = args
    app["state"] = {"photo_count": 0, "last_photo": None, "camera_error": None}
    app.add_routes([web.get("/", index), web.get("/ws", websocket),
                    web.get("/preview.jpg", preview)])
    app.cleanup_ctx.append(run_background_tasks)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        app["photo_frame_path"] = Path(directory) / "photo.jpg"
        app["preview_path"] = Path(directory) / "preview.jpg"
        web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
