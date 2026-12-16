// kt-haptic: drive the trackpad's haptic motor from JSON-line commands on stdin.
//
// Device lookup and actuation calls follow os6/nospeaker (MIT): MultitouchSupport.framework,
// MTActuatorCreateFromDeviceID + MTActuatorOpen, MTActuationCreateFromDictionary + MTActuationActuate.
//
// stdin, one command per line:
//   {"tones":[{"f":Hz,"s":0..1,"d_ms":ms}, ...]}   play the tones together
//   {"stop":true}                                  exit
// stdout, one reply per command: {"ok":true|false,"kr":N,"t_ns":N,"d_ms":N}
//
// The Python SafetyGovernor is the primary safety layer. This helper also enforces hard limits on
// its own so it is safe if run by hand: strength sum <= 1, level <= 1, d_ms <= 1000 per command, and
// at most 50% on-time over any 10 s window (commands over budget are truncated or refused).
//
// Usage: kt-haptic [--probe] [--sweep F0 F1 [--seconds S]]

import Foundation

let kMaxCommandMS = 1000.0
let kDutyLimit = 0.5
let kWindowS = 10.0
let kMinHz = 50.0
let kMaxHz = 4000.0

let mt = dlopen("/System/Library/PrivateFrameworks/MultitouchSupport.framework/MultitouchSupport", RTLD_NOW)
func sym<T>(_ name: String, _: T.Type) -> T? {
    guard let mt, let p = dlsym(mt, name) else { return nil }
    return unsafeBitCast(p, to: T.self)
}

typealias CreateList = @convention(c) () -> Unmanaged<CFArray>?
typealias GetID = @convention(c) (UnsafeMutableRawPointer, UnsafeMutablePointer<UInt64>) -> Int32
typealias IsBuiltIn = @convention(c) (UnsafeMutableRawPointer) -> Bool
typealias ActuatorCreate = @convention(c) (UInt64) -> Unmanaged<CFTypeRef>?
typealias ActuatorOpen = @convention(c) (CFTypeRef) -> Int32
typealias ActuatorClose = @convention(c) (CFTypeRef) -> Int32
typealias ActuationCreate = @convention(c) (CFDictionary, Int32) -> UnsafeMutableRawPointer?
typealias ActuationPlay = @convention(c) (UnsafeMutableRawPointer, UnsafeMutableRawPointer, UInt32, Float, Float) -> Int32

let createList = sym("MTDeviceCreateList", CreateList.self)
let getID = sym("MTDeviceGetDeviceID", GetID.self)
let isBuiltIn = sym("MTDeviceIsBuiltIn", IsBuiltIn.self)
let actuatorCreate = sym("MTActuatorCreateFromDeviceID", ActuatorCreate.self)
let actuatorOpen = sym("MTActuatorOpen", ActuatorOpen.self)
let actuatorClose = sym("MTActuatorClose", ActuatorClose.self)
let actuationCreate = sym("MTActuationCreateFromDictionary", ActuationCreate.self)
let actuationPlay = sym("MTActuationActuate", ActuationPlay.self)

var timebase = mach_timebase_info_data_t()
func nowNs() -> UInt64 { mach_absolute_time() * UInt64(timebase.numer) / UInt64(timebase.denom) }
func nowS() -> Double { Double(nowNs()) / 1e9 }

func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { return }
    FileHandle.standardOutput.write(data + Data("\n".utf8))
}

func die(_ msg: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data("kt-haptic: \(msg)\n".utf8))
    exit(code)
}

struct Device { let id: UInt64; let builtIn: Bool }

func listDevices() -> [Device] {
    guard let createList, let getID, let list = createList()?.takeRetainedValue() else { return [] }
    var out: [Device] = []
    for i in 0..<CFArrayGetCount(list) {
        guard let raw = CFArrayGetValueAtIndex(list, i) else { continue }
        let dev = UnsafeMutableRawPointer(mutating: raw)
        var id: UInt64 = 0
        if getID(dev, &id) == 0 { out.append(Device(id: id, builtIn: isBuiltIn?(dev) ?? false)) }
    }
    return out
}

/// Opens the built-in trackpad's actuator. Returns (actuator, device id, kr of the last open attempt).
func openMotor() -> (CFTypeRef?, UInt64, Int32) {
    guard let actuatorCreate, let actuatorOpen, actuationCreate != nil, actuationPlay != nil else {
        die("MultitouchSupport symbols missing on this macOS")
    }
    var lastKr: Int32 = -1
    for d in listDevices().sorted(by: { $0.builtIn && !$1.builtIn }) {
        guard let ref = actuatorCreate(d.id)?.takeRetainedValue() else { continue }
        lastKr = actuatorOpen(ref)
        if lastKr == 0 { return (ref, d.id, 0) }
    }
    return (nil, 0, lastKr)
}

/// Last-line duty limiter: on-intervals in the past window, same rule as the Python governor.
final class DutyGuard {
    var intervals: [(Double, Double)] = []

    func onTime(since start: Double, until end: Double) -> Double {
        var total = 0.0, cursor = start
        for (a, b) in intervals.sorted(by: { $0.0 < $1.0 }) {
            let lo = max(a, cursor), hi = min(b, end)
            if hi > lo { total += hi - lo; cursor = hi }
        }
        return total
    }

    /// Returns the allowed duration in ms (0 = refused) and records it.
    func admit(_ ms: Double, at t: Double) -> Double {
        intervals.removeAll { $0.1 < t - kWindowS }
        // the motor queues actuations, so a command sent while one is playing starts
        // when that one ends (same booking as the Python governor)
        let s = intervals.map { $0.1 }.reduce(t, max)
        // Largest g <= want with onTime(s + g - window, s) + g <= limit (shrinking g can add past).
        var allowed = min(ms, kMaxCommandMS) / 1000
        for _ in 0..<50 {
            let past = onTime(since: s + allowed - kWindowS, until: s)
            let next = max(0, min(allowed, kDutyLimit * kWindowS - past))
            if allowed - next < 1e-9 { break }
            allowed = next
        }
        if allowed * 1000 < 1 { return 0 }
        intervals.append((s, s + allowed))
        return allowed * 1000
    }
}

struct Tone { let hz: Double; let strength: Double; let ms: Double }

func parseTones(_ obj: [String: Any]) -> [Tone] {
    let raw = obj["tones"] as? [[String: Any]] ?? []
    return raw.compactMap { t in
        guard let f = (t["f"] as? NSNumber)?.doubleValue,
              let d = (t["d_ms"] as? NSNumber)?.doubleValue else { return nil }
        let s = (t["s"] as? NSNumber)?.doubleValue ?? 1
        return Tone(hz: min(kMaxHz, max(kMinHz, f)), strength: min(1, max(0, s)), ms: max(0, d))
    }
}

let duty = DutyGuard()

/// Plays tones together. Strengths are normalized so they never sum past 1 (the normal maximum).
func play(_ tones: [Tone], motor: UnsafeMutableRawPointer) -> [String: Any] {
    let want = tones.map(\.ms).max() ?? 0
    guard !tones.isEmpty, want > 0 else { return ["ok": false, "kr": -1, "d_ms": 0] }
    let t = nowS()
    let ms = duty.admit(want, at: t)
    guard ms > 0 else { return ["ok": false, "kr": -2, "d_ms": 0, "t_ns": nowNs()] }
    let sum = tones.reduce(0) { $0 + $1.strength }
    let norm = max(sum, 1)
    let shape: [String: Any] = [
        "BaseWaveform": ["Type": "Gaussian", "Amplitude": 0.0, "DurationMS": ms],
        "Tones": tones.map {
            ["Type": "Sine", "Amplitude": $0.strength / norm, "DurationMS": min($0.ms, ms),
             "DelayMS": 0.0, "FrequencykHz": $0.hz / 1000]
        },
    ]
    guard let act = actuationCreate!(shape as CFDictionary, 0) else {
        return ["ok": false, "kr": -3, "d_ms": 0, "t_ns": nowNs()]
    }
    let kr = actuationPlay!(act, motor, 0, 1.0, 0)
    Unmanaged<AnyObject>.fromOpaque(act).release()
    return ["ok": kr == 0, "kr": Int(kr), "d_ms": ms, "t_ns": nowNs()]
}

func probe() -> Int32 {
    let devs = listDevices()
    for d in devs { emit(["device": d.id, "built_in": d.builtIn]) }
    let (ref, id, kr) = openMotor()
    emit(["actuator_open": ref != nil, "device": id, "kr": Int(kr), "symbols_ok": actuationPlay != nil])
    if let ref { _ = actuatorClose?(ref) }
    return ref != nil ? 0 : 2
}

func serve(motor: UnsafeMutableRawPointer) {
    while let line = readLine() {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            emit(["ok": false, "kr": -4, "error": "bad json"]); continue
        }
        if obj["stop"] as? Bool == true { return }
        emit(play(parseTones(obj), motor: motor))
    }
}

/// Log sweep from f0 to f1 over `seconds`, in ~20 ms segments, subject to the duty guard.
func sweep(_ f0: Double, _ f1: Double, seconds: Double, motor: UnsafeMutableRawPointer) {
    let start = nowS()
    var t = 0.0
    while t < seconds {
        let f = f0 * pow(f1 / f0, t / seconds)
        let seg = max(1, (0.02 * f).rounded()) / f
        let r = play([Tone(hz: f, strength: 1, ms: seg * 1000)], motor: motor)
        if (r["kr"] as? Int) == -2 { emit(["sweep": "duty_limited", "t_s": t]); return }
        t += seg
        let wait = start + t - nowS()
        if wait > 0 { usleep(useconds_t(wait * 1e6)) }
    }
}

signal(SIGPIPE, SIG_DFL)
mach_timebase_info(&timebase)
var args = Array(CommandLine.arguments.dropFirst())
if args.first == "--probe" { exit(probe()) }

let (motorRef, _, openKr) = openMotor()
guard let motorRef else { die("could not open the trackpad actuator (kr=\(openKr))", code: 2) }
let motorPtr = Unmanaged.passUnretained(motorRef as AnyObject).toOpaque()

if args.first == "--sweep" {
    guard args.count >= 3, let f0 = Double(args[1]), let f1 = Double(args[2]) else {
        die("usage: kt-haptic --sweep F0 F1 [--seconds S]", code: 64)
    }
    var seconds = 2.0
    if args.count >= 5, args[3] == "--seconds", let s = Double(args[4]) { seconds = s }
    sweep(max(kMinHz, f0), min(kMaxHz, f1), seconds: seconds, motor: motorPtr)
} else if args.isEmpty {
    serve(motor: motorPtr)
} else {
    die("usage: kt-haptic [--probe] [--sweep F0 F1 [--seconds S]]", code: 64)
}
_ = actuatorClose?(motorRef)
