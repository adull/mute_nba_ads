import sounddevice as sd
from simple_term_menu import TerminalMenu

def choose_input_device():
    devices = sd.query_devices()
    print(devices)

    input_devs = [
        (idx, d) for idx, d in enumerate(devices)
        if d.get("max_input_channels", 0) > 0
    ]

    if not input_devs:
        raise RuntimeError("No input devices found.")

    menu_items = []
    for idx, d in input_devs:
        name = d["name"]
        ins = d["max_input_channels"]
        sr = d.get("default_samplerate")
        menu_items.append(f"[{idx}] {name} (inputs={ins}, default_samplerate={sr})")

    menu = TerminalMenu(
        menu_items,
        title="Select input device (↑/↓ then Enter):",
        cycle_cursor=True
    )
    choice = menu.show()
    if choice is None:
        raise SystemExit("No device selected.")

    device_index = input_devs[choice][0]
    dev_info = devices[device_index]
    return device_index, dev_info

def pick_channels(dev_info, preferred=2):
    max_in = int(dev_info.get(
        "max_input_channels", 1
    ))
    return min(preferred, max_in)