// Records one microphone to a WAV file using Apple's own capture API.
//
//     mac_recorder "<exact mic name>" out.wav      (stops on "q" or EOF on stdin)
//
// Why this exists: ffmpeg 4.4's avfoundation input glitched on the iPhone Continuity mic,
// dropping or mis-joining a 512-sample buffer about 1.7 times a second. Every one of those
// joins is a click, and a voice model trained on them sounds sharp and choppy. The same
// mic recorded through AVCaptureSession here is clean and full-length.
// studio.py compiles this on first use (swiftc ships with the Xcode command line tools).

import AVFoundation

let args = CommandLine.arguments
guard args.count == 3 else {
    FileHandle.standardError.write("usage: mac_recorder <mic name> <out.wav>\n".data(using: .utf8)!)
    exit(2)
}
let want = args[1]
let out = URL(fileURLWithPath: args[2])

let discovery = AVCaptureDevice.DiscoverySession(
    deviceTypes: [.microphone, .external], mediaType: .audio, position: .unspecified)
guard let device = discovery.devices.first(where: { $0.localizedName == want }) else {
    let names = discovery.devices.map { $0.localizedName }.joined(separator: ", ")
    FileHandle.standardError.write("no mic named '\(want)'. Available: \(names)\n".data(using: .utf8)!)
    exit(1)
}

let session = AVCaptureSession()
let output = AVCaptureAudioFileOutput()
do {
    session.addInput(try AVCaptureDeviceInput(device: device))
} catch {
    FileHandle.standardError.write("can't open mic: \(error)\n".data(using: .utf8)!)
    exit(1)
}
session.addOutput(output)

final class Finish: NSObject, AVCaptureFileOutputRecordingDelegate {
    func fileOutput(_ o: AVCaptureFileOutput, didFinishRecordingTo u: URL,
                    from c: [AVCaptureConnection], error: Error?) {
        if let error = error as NSError?,
           (error.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool) != true {
            FileHandle.standardError.write("recording failed: \(error)\n".data(using: .utf8)!)
            exit(1)
        }
        exit(0)
    }
}
let finish = Finish()

session.startRunning()
output.startRecording(to: out, outputFileType: .wav, recordingDelegate: finish)
print("recording", terminator: "\n")
fflush(stdout)

// Stop when the parent writes "q" or closes stdin.
DispatchQueue.global().async {
    while let line = readLine(strippingNewline: true) {
        if line.hasPrefix("q") { break }
    }
    DispatchQueue.main.async { output.stopRecording() }
}
RunLoop.main.run()
