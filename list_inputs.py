import sounddevice as sd

def main():
    print("sounddevice / PortAudio devices\n")

    default_in, default_out = sd.default.device
    print(f"Default input index:  {default_in}")
    print(f"Default output index: {default_out}\n")

    devices = sd.query_devices()

    for i, d in enumerate(devices):
        name = d.get("name", "")
        hostapi = d.get("hostapi", None)
        max_in = d.get("max_input_channels", 0)
        max_out = d.get("max_output_channels", 0)
        sr = d.get("default_samplerate", None)

        flags = []
        if i == default_in:
            flags.append("DEFAULT_IN")
        if i == default_out:
            flags.append("DEFAULT_OUT")
        if max_in > 0:
            flags.append("HAS_INPUT")
        if max_out > 0:
            flags.append("HAS_OUTPUT")

        flag_str = (" [" + ", ".join(flags) + "]") if flags else ""

        print(f"#{i}{flag_str}")
        print(f"  name: {name}")
        print(f"  hostapi: {hostapi} ({sd.query_hostapis(hostapi)['name'] if hostapi is not None else 'unknown'})")
        print(f"  max_input_channels:  {max_in}")
        print(f"  max_output_channels: {max_out}")
        print(f"  default_samplerate:  {sr}")
        print()

if __name__ == "__main__":
    main()

