// kt-keytap: listen-only keyboard event tap, streamed to stdout on the kt-imu clock.
//
// Output, one CSV line per event:  t_ns,down|up,keycode,char,ev_ts,rep
//   t_ns   mach_absolute_time in ns at the callback (same clock as kt-imu)
//   char   the typed character, CSV-quoted when needed (empty for non-printing keys)
//   ev_ts  the event's own CGEventTimestamp, raw, for clock checks
//   rep    1 if the key-down is an OS auto-repeat (key held), not a physical press
//
// Needs Input Monitoring for the terminal app that runs it. Without it the tap cannot be created and
// this prints how to grant it and exits 3. It never asks macOS to show the permission prompt.
//
// Usage: kt-keytap [--probe] [--seconds S]

import ApplicationServices
import Foundation

var timebase = mach_timebase_info_data_t()
func nowNs() -> UInt64 { mach_absolute_time() * UInt64(timebase.numer) / UInt64(timebase.denom) }

func err(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

func terminalApp() -> String {
    let env = ProcessInfo.processInfo.environment
    return env["TERM_PROGRAM"] ?? env["__CFBundleIdentifier"] ?? "your terminal app"
}

func denied() -> Never {
    err("""
    kt-keytap: cannot listen to the keyboard (Input Monitoring not granted).
      Grant Input Monitoring to \(terminalApp()):
      System Settings > Privacy & Security > Input Monitoring > enable it, then quit and reopen it.
    """)
    exit(3)
}

func csvField(_ s: String) -> String {
    if s.contains(",") || s.contains("\"") || s.contains("\n") || s.contains("\r") {
        return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
    return s
}

func typedChar(_ event: CGEvent) -> String {
    var length = 0
    var chars = [UniChar](repeating: 0, count: 4)
    event.keyboardGetUnicodeString(maxStringLength: 4, actualStringLength: &length, unicodeString: &chars)
    let s = String(utf16CodeUnits: chars, count: length)
    return s.unicodeScalars.allSatisfy { $0.value >= 0x20 && $0.value != 0x7F } ? s : ""
}

let callback: CGEventTapCallBack = { _, type, event, _ in
    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
        err("kt-keytap: tap disabled (\(type.rawValue))")
        return Unmanaged.passUnretained(event)
    }
    let t = nowNs()
    let kind = type == .keyDown ? "down" : "up"
    let code = event.getIntegerValueField(.keyboardEventKeycode)
    let rep = type == .keyDown ? event.getIntegerValueField(.keyboardEventAutorepeat) : 0
    let line = "\(t),\(kind),\(code),\(csvField(typedChar(event))),\(event.timestamp),\(rep)\n"
    FileHandle.standardOutput.write(Data(line.utf8))
    return Unmanaged.passUnretained(event)
}

func run(seconds: Double) -> Int32 {
    let mask = (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.keyUp.rawValue)
    guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
                                      options: .listenOnly, eventsOfInterest: CGEventMask(mask),
                                      callback: callback, userInfo: nil) else { denied() }
    let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
    CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
    CGEvent.tapEnable(tap: tap, enable: true)
    let deadline = seconds > 0 ? Date().addingTimeInterval(seconds) : Date.distantFuture
    // stdout may be a file (record), so SIGPIPE never comes if the caller is killed: a
    // keyboard tap left running after its parent died would be a real keylogger
    let parent = getppid()
    while Date() < deadline && getppid() == parent { CFRunLoopRunInMode(.defaultMode, 0.5, false) }
    return 0
}

signal(SIGPIPE, SIG_DFL)
mach_timebase_info(&timebase)
let args = Array(CommandLine.arguments.dropFirst())
if args.first == "--probe" {
    let ok = CGPreflightListenEventAccess()
    print("input_monitoring=\(ok ? "granted" : "denied") terminal=\(terminalApp())")
    exit(ok ? 0 : 3)
}
var seconds = 0.0
if args.count == 2, args[0] == "--seconds", let s = Double(args[1]) {
    seconds = s
} else if !args.isEmpty {
    err("usage: kt-keytap [--probe] [--seconds S]"); exit(64)
}
if !CGPreflightListenEventAccess() { denied() }
exit(run(seconds: seconds))
