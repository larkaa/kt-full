// kt-imu: stream the Apple Silicon SPU accelerometer (or gyro) to stdout.
//
// Device: AppleSPUHIDDevice, vendor usage page 0xFF00, usage 3 (accel) / 9 (gyro).
// Report: 22 bytes, little-endian int32 x,y,z at offset 6, Q16 (raw / 65536 = g or deg/s).
// Access path follows olvvier/apple-silicon-accelerometer and taigrr/apple-silicon-accelerometer (MIT).
//
// Output (text):   t_ns,x,y,z        one line per report, raw int32 counts
// Output (--bin):  <u64 t_ns><i32 x><i32 y><i32 z> little-endian, 20 bytes per record
// t_ns is mach_absolute_time converted to ns (same clock as kt-keytap).
//
// Usage: kt-imu [--probe] [--bin] [--gyro] [--decimate N] [--seconds S]
//
// Accel + gyro: `keytremor record` runs two instances (one with --gyro); both stamp with
// mach_absolute_time, so the streams align without a shared process. Works without sudo
// on macOS 26.6.2 (M5).

import Foundation
import IOKit
import IOKit.hid

let kPageVendor = 0xFF00
let kUsageAccel = 3
let kUsageGyro = 9
let kReportLen = 22
let kDataOffset = 6
let kReportIntervalUS: Int32 = 1000
let kBufSize = 4096

struct Options {
    var probe = false
    var binary = false
    var usage = kUsageAccel
    var decimate = 1
    var seconds: Double = 0
}

func parseOptions() -> Options {
    var o = Options()
    var args = CommandLine.arguments.dropFirst().makeIterator()
    while let a = args.next() {
        switch a {
        case "--probe": o.probe = true
        case "--bin": o.binary = true
        case "--gyro": o.usage = kUsageGyro
        case "--decimate": o.decimate = max(1, Int(args.next() ?? "1") ?? 1)
        case "--seconds": o.seconds = Double(args.next() ?? "0") ?? 0
        default:
            FileHandle.standardError.write("usage: kt-imu [--probe] [--bin] [--gyro] [--decimate N] [--seconds S]\n".data(using: .utf8)!)
            exit(64)
        }
    }
    return o
}

var timebase = mach_timebase_info_data_t()
func nowNs() -> UInt64 {
    return mach_absolute_time() * UInt64(timebase.numer) / UInt64(timebase.denom)
}

func intProp(_ svc: io_service_t, _ key: String) -> Int? {
    guard let ref = IORegistryEntryCreateCFProperty(svc, key as CFString, kCFAllocatorDefault, 0) else { return nil }
    return (ref.takeRetainedValue() as? NSNumber)?.intValue
}

func services(_ name: String) -> [io_service_t] {
    var it: io_iterator_t = 0
    guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching(name), &it) == KERN_SUCCESS else { return [] }
    defer { IOObjectRelease(it) }
    var out: [io_service_t] = []
    while case let s = IOIteratorNext(it), s != 0 { out.append(s) }
    return out
}

/// Ask the SPU drivers to start reporting. Fails silently without root.
func wakeDrivers() -> [kern_return_t] {
    var results: [kern_return_t] = []
    for svc in services("AppleSPUHIDDriver") {
        let props: [(String, Int32)] = [
            ("SensorPropertyReportingState", 1),
            ("SensorPropertyPowerState", 1),
            ("ReportInterval", kReportIntervalUS),
        ]
        for (k, v) in props {
            results.append(IORegistryEntrySetCFProperty(svc, k as CFString, NSNumber(value: v)))
        }
        IOObjectRelease(svc)
    }
    return results
}

func findDevice(usage: Int) -> io_service_t? {
    var found: io_service_t?
    for svc in services("AppleSPUHIDDevice") {
        if found == nil && intProp(svc, "PrimaryUsagePage") == kPageVendor && intProp(svc, "PrimaryUsage") == usage {
            found = svc
        } else {
            IOObjectRelease(svc)
        }
    }
    return found
}

func hex(_ kr: Int32) -> String { String(format: "0x%08x", UInt32(bitPattern: kr)) }

func probe() -> Int32 {
    print("uid=\(getuid())")
    for svc in services("AppleSPUHIDDevice") {
        let page = intProp(svc, "PrimaryUsagePage") ?? -1
        let usage = intProp(svc, "PrimaryUsage") ?? -1
        print(String(format: "device page=0x%04x usage=%d", page, usage))
        IOObjectRelease(svc)
    }
    let wake = wakeDrivers()
    print("wake_drivers set_property results=\(wake.map(hex))")
    guard let svc = findDevice(usage: kUsageAccel) else {
        print("accel=not_found"); return 1
    }
    defer { IOObjectRelease(svc) }
    guard let dev = IOHIDDeviceCreate(kCFAllocatorDefault, svc) else {
        print("accel=found create=failed"); return 1
    }
    let kr = IOHIDDeviceOpen(dev, IOOptionBits(kIOHIDOptionsTypeNone))
    print("accel=found open=\(kr == kIOReturnSuccess ? "ok" : "failed") kr=\(hex(kr))")
    if kr == kIOReturnSuccess { IOHIDDeviceClose(dev, IOOptionBits(kIOHIDOptionsTypeNone)) }
    return kr == kIOReturnSuccess ? 0 : 2
}

final class Streamer {
    let binary: Bool
    let decimate: Int
    var count = 0
    let out = FileHandle.standardOutput

    init(binary: Bool, decimate: Int) { self.binary = binary; self.decimate = decimate }

    func handle(_ report: UnsafePointer<UInt8>, _ length: Int) {
        guard length == kReportLen else { return }
        count += 1
        if count % decimate != 0 { return }
        let t = nowNs()
        let raw = UnsafeRawPointer(report)
        let x = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: kDataOffset, as: Int32.self))
        let y = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: kDataOffset + 4, as: Int32.self))
        let z = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: kDataOffset + 8, as: Int32.self))
        if binary {
            var rec = (t.littleEndian, x.littleEndian, y.littleEndian, z.littleEndian)
            withUnsafeBytes(of: &rec) { out.write(Data($0.prefix(20))) }
        } else {
            out.write("\(t),\(x),\(y),\(z)\n".data(using: .utf8)!)
        }
    }
}

func stream(_ o: Options) -> Int32 {
    _ = wakeDrivers()
    guard let svc = findDevice(usage: o.usage) else {
        FileHandle.standardError.write("kt-imu: IMU device not found\n".data(using: .utf8)!); return 1
    }
    defer { IOObjectRelease(svc) }
    guard let dev = IOHIDDeviceCreate(kCFAllocatorDefault, svc) else { return 1 }
    let kr = IOHIDDeviceOpen(dev, IOOptionBits(kIOHIDOptionsTypeNone))
    guard kr == kIOReturnSuccess else {
        FileHandle.standardError.write("kt-imu: open failed kr=\(hex(kr)) (run with sudo)\n".data(using: .utf8)!)
        return 2
    }
    let streamer = Streamer(binary: o.binary, decimate: o.decimate)
    let ctx = Unmanaged.passRetained(streamer).toOpaque()
    let buf = UnsafeMutablePointer<UInt8>.allocate(capacity: kBufSize)
    let cb: IOHIDReportCallback = { ctx, _, _, _, _, report, length in
        Unmanaged<Streamer>.fromOpaque(ctx!).takeUnretainedValue().handle(report, length)
    }
    IOHIDDeviceRegisterInputReportCallback(dev, buf, kBufSize, cb, ctx)
    IOHIDDeviceScheduleWithRunLoop(dev, CFRunLoopGetCurrent(), CFRunLoopMode.defaultMode.rawValue)
    let deadline = o.seconds > 0 ? Date().addingTimeInterval(o.seconds) : Date.distantFuture
    // stdout may be a file (record), so SIGPIPE never comes if the caller is killed:
    // being re-parented is the only sign that nobody will stop us
    let parent = getppid()
    while Date() < deadline && getppid() == parent {
        CFRunLoopRunInMode(CFRunLoopMode.defaultMode, 0.5, false)
    }
    IOHIDDeviceClose(dev, IOOptionBits(kIOHIDOptionsTypeNone))
    return 0
}

signal(SIGPIPE, SIG_DFL)
mach_timebase_info(&timebase)
let opts = parseOptions()
exit(opts.probe ? probe() : stream(opts))
