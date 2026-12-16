// kt-hidtime: recover keystroke TIMING with no permission prompt, the way BRUTUS does.
//
// Two unprivileged, non-TCC APIs, no event tap, no Input Monitoring, no Accessibility:
//   1. HIDIdleTime, an integer property (nanoseconds since the last HID event) on the
//      IOHIDSystem registry node. Read with IORegistryEntryCreateCFProperty in a tight loop;
//      it resets toward zero on every HID event, so a drop between two reads marks an event
//      at  now - idle.  No privilege, session or TCC requirement (readable even over ioreg).
//   2. CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType:) — time since the
//      last event OF A GIVEN TYPE. Querying keyDown / keyUp / pointer types at each reset says
//      which kind of event that reset was, so trackpad/mouse resets can be dropped. Needs only
//      an active GUI login (console user); not TCC-gated.
//
// It deliberately calls NO tap API (CGEvent.tapCreate) and NO accessibility/preflight API, so
// it can never trip a TCC prompt. kt-keytap (the ground-truth recorder) is the only helper that
// needs Input Monitoring; this one is the permission-free attacker's timing source.
//
// Output (text), one CSV line per detected HID reset:
//   t_ns,down_ms,up_ms,ptr_ms
//     t_ns    mach_absolute_time in ns at the event (now - idle); SAME clock as kt-imu/kt-keytap
//     down_ms seconds*1000 since the last keyDown, at the instant of this reset
//     up_ms   ... since the last keyUp
//     ptr_ms  ... since the last pointer event (min over mouse/scroll/tablet types)
//   The smallest of the three (~0) classifies the reset; keytremor/hidtime.py debounces and
//   keeps keyDown resets as keystroke onsets. Classification/debounce live in Python so they
//   are unit-testable; this helper just reports each reset with its three deltas.
//
// Usage: kt-hidtime [--probe] [--seconds S] [--max-hz H] [--classify]
//   --probe     read HIDIdleTime once, measure poll rate, check CGEventSource, exit
//   --seconds S stop after S seconds (default: run until the parent process goes away)
//   --max-hz H  cap the poll loop near H iterations/s (default: uncapped, ~as fast as possible)
//   --classify  also append a 4th column: keydown|keyup|pointer (the Swift-side classification)

import Foundation
import IOKit
import CoreGraphics

let kIdleKey = "HIDIdleTime"
let kPointerTypes: [CGEventType] = [
    .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp,
    .mouseMoved, .leftMouseDragged, .rightMouseDragged, .scrollWheel,
    .otherMouseDown, .otherMouseUp, .otherMouseDragged, .tabletPointer,
]

var timebase = mach_timebase_info_data_t()
func nowNs() -> UInt64 { mach_absolute_time() * UInt64(timebase.numer) / UInt64(timebase.denom) }
func err(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

struct Options {
    var probe = false
    var seconds: Double = 0
    var maxHz: Double = 0
    var classify = false
}

func parseOptions() -> Options {
    var o = Options()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let a = it.next() {
        switch a {
        case "--probe": o.probe = true
        case "--classify": o.classify = true
        case "--seconds": o.seconds = Double(it.next() ?? "0") ?? 0
        case "--max-hz": o.maxHz = Double(it.next() ?? "0") ?? 0
        default:
            err("usage: kt-hidtime [--probe] [--seconds S] [--max-hz H] [--classify]")
            exit(64)
        }
    }
    return o
}

/// The IOHIDSystem registry node. No privilege or TCC authorization is needed to match it.
func hidSystemService() -> io_service_t {
    return IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOHIDSystem"))
}

/// Read HIDIdleTime (ns since the last HID event). Returns nil only if the property is missing.
@inline(__always)
func readIdleNs(_ svc: io_service_t) -> Int64? {
    guard let ref = IORegistryEntryCreateCFProperty(svc, kIdleKey as CFString, kCFAllocatorDefault, 0) else {
        return nil
    }
    return (ref.takeRetainedValue() as? NSNumber)?.int64Value
}

@inline(__always)
func secondsSince(_ type: CGEventType) -> Double {
    return CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: type)
}

@inline(__always)
func pointerSecondsSince() -> Double {
    var best = Double.greatestFiniteMagnitude
    for t in kPointerTypes { best = min(best, secondsSince(t)) }
    return best
}

func classify(_ down: Double, _ up: Double, _ ptr: Double) -> String {
    if down <= up && down <= ptr { return "keydown" }
    if up <= ptr { return "keyup" }
    return "pointer"
}

func probe() -> Int32 {
    print("uid=\(getuid())")
    let svc = hidSystemService()
    guard svc != 0 else { print("iohidsystem=not_found"); return 1 }
    defer { IOObjectRelease(svc) }
    guard let idle = readIdleNs(svc) else { print("hid_idle=unreadable"); return 2 }
    print("hid_idle_ns=\(idle) (~\(String(format: "%.3f", Double(idle) / 1e9)) s)")
    // Measure the poll rate: how many reads/s of HIDIdleTime we sustain.
    let probeS = 0.3
    var reads = 0
    let deadline = Date().addingTimeInterval(probeS)
    while Date() < deadline { _ = readIdleNs(svc); reads += 1 }
    let hz = Double(reads) / probeS
    print("poll_rate_hz=\(Int(hz)) (\(String(format: "%.2f", hz / 1000)) kHz)")
    print("poll_period_us=\(String(format: "%.3f", 1e6 / hz))")
    // CGEventSource sanity: finite non-negative seconds means the console-user query works.
    let d = secondsSince(.keyDown), u = secondsSince(.keyUp), p = pointerSecondsSince()
    let ok = d.isFinite && d >= 0 && u.isFinite && p.isFinite
    print("cgeventsource=\(ok ? "ok" : "unavailable") since_keydown_s=\(String(format: "%.3f", d)) " +
          "since_keyup_s=\(String(format: "%.3f", u)) since_pointer_s=\(String(format: "%.3f", p))")
    print("tcc=none (no tap, no preflight, no accessibility API called)")
    return 0
}

func stream(_ o: Options) -> Int32 {
    let svc = hidSystemService()
    guard svc != 0 else { err("kt-hidtime: IOHIDSystem not found"); return 1 }
    defer { IOObjectRelease(svc) }
    guard var prev = readIdleNs(svc) else { err("kt-hidtime: HIDIdleTime unreadable"); return 2 }
    let out = FileHandle.standardOutput
    let deadline = o.seconds > 0 ? Date().addingTimeInterval(o.seconds) : Date.distantFuture
    let parent = getppid()
    // A tiny sleep per iteration if the caller asked for a capped rate (saves CPU); else spin.
    let sleepUs = o.maxHz > 0 ? UInt32(max(0.0, 1e6 / o.maxHz)) : 0
    // Re-check the clock / parent only every CHECK reads: Date() and getppid() are syscalls and
    // would otherwise dominate the uncapped poll loop.
    let CHECK = 2048
    var tick = 0
    var running = true
    while running {
        guard let cur = readIdleNs(svc) else { continue }
        if cur < prev {
            // A HID event reset the counter since the previous read. Its time is now - idle.
            let t = Int64(bitPattern: nowNs()) - cur
            let down = secondsSince(.keyDown) * 1000
            let up = secondsSince(.keyUp) * 1000
            let ptr = pointerSecondsSince() * 1000
            var line = "\(t),\(String(format: "%.3f", down)),\(String(format: "%.3f", up)),\(String(format: "%.3f", ptr))"
            if o.classify { line += ",\(classify(down, up, ptr))" }
            out.write(Data((line + "\n").utf8))
        }
        prev = cur
        if sleepUs > 0 { usleep(sleepUs) }
        tick += 1
        if tick >= CHECK {
            tick = 0
            running = Date() < deadline && getppid() == parent
        }
    }
    return 0
}

signal(SIGPIPE, SIG_DFL)
mach_timebase_info(&timebase)
let opts = parseOptions()
exit(opts.probe ? probe() : stream(opts))
