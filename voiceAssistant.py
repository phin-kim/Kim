
import asyncio
import ctypes
import datetime
import io
import os
import subprocess
import tempfile
import time
import urllib.parse
import webbrowser

import edge_tts
import pyautogui
import pygetwindow as gw
import pyperclip
import pyttsx3
import requests
import scipy.io.wavfile as wav
import sounddevice as sd
import speech_recognition as sr
from pynput import keyboard

# 1. SAFETY & INSTANT ESC KILL-SWITCH
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.1
VOICE = "en-GB-SoniaNeural"

INVENTORY_AUTOMATION=r"c:\Users\User\Desktop\Github\Automation\Freshdrop_Admin_Inventory\uploadImages.py"
WORKSPACE_FOLDER=r"C:\Users\User\Desktop\Github"
WAKE_WORD='assistant'

EXIT_COMMANDS = ("goodbye", "exit", "shut down", "stop listening")
def on_key_press(key):
    if key == keyboard.Key.esc:
        print("\n[ESC] Pressed! Shutting down Voice Assistant immediately.")
        os._exit(0)


keyboard.Listener(on_press=on_key_press).start()

# Text to speech engine gives assistant a spoken voice
async def _save_speech(text: str, file_path: str):
    communicate = edge_tts.Communicate(text, VOICE)
    await communicate.save(file_path)

def speak(text: str):
    print(f"Assistant: {text}")
    temp_mp3 = os.path.join(tempfile.gettempdir(), "assistant_voice.mp3")
    asyncio.run(_save_speech(text, temp_mp3))

    # Play MP3 natively using Windows' built-in multimedia API (no pygame needed)
    winmm = ctypes.windll.winmm
    winmm.mciSendStringW(f'open "{temp_mp3}" type mpegvideo alias voice', None, 0, None)
    winmm.mciSendStringW("play voice wait", None, 0, None)
    winmm.mciSendStringW("close voice", None, 0, None)
# microphone listener use sound device ans scipy-no pyaudio needed
recognizer = sr.Recognizer()
def listen(duration: int = 5)->str:
    sample_rate=16000
    print(f"\n Listening for {duration}s ...(Speak a command or press ESC to quit)")

    recording = sd.rec(
        int(duration * sample_rate),
        samplerate =sample_rate,
        channels=1,
        dtype='int16'
    )
    sd.wait()
    wav_buffer =io.BytesIO()
    wav.write(wav_buffer,sample_rate,recording)
    wav_buffer.seek(0)
    try:
        with sr.AudioFile(wav_buffer) as source:
            audio = recognizer.record(source)
        command = recognizer.recognize_google(audio).lower()
        print(f"You said: '{command}")
        return command
    except sr.UnknownValueError:
        return ""
    except sr.RequestError as err:
        speak(f"Speech service error:{err}")
        return ''
# upgraded daily command router
def execute_command(cmd:str):
    print(f"Command received:'{cmd}'")
    # launch freshdrop inventory collector in a fresh terminal

    if 'inventory' in cmd :
        speak('Launching Freshdrop Inventory collector')
        subprocess.Popen(['cmd','/k','python',INVENTORY_AUTOMATION],creategflags = subprocess.CREATE_NEW_CONSOLE)
    elif 'code' in cmd or 'vs code'in cmd or 'workspace' in cmd:
        speak("Launching your workspace")
        subprocess.Popen('code',WORKSPACE_FOLDER,shell=True)
    elif 'open brave' in cmd or 'brave' in cmd:
        speak("Opening brave browser")
        subprocess.Popen(['cmd','/c','start','','brave'])
    #close specific windows by spoken name eg Assistant close chrome
    elif cmd.startswith("close "):
        target = cmd.replace('close','',1).strip()
        matching_windows = [ w for w in gw.getAllWindows()
        if target in w.title.lower() and w.title.strip() !='']
        if not matching_windows:
            speak(f"I couldn't find any open window matching {target}")
        else:
            for win in matching_windows:
                try:
                    win.close()
                except Exception:
                    pass
            speak(f'Closed {len(matching_windows)} {target} window')

    elif 'screenshot'in cmd:
        filename = datetime.datetime.now().strftime('screenshot_%Y%m%d_%H%M%S.png')
        save_path = os.path.join(os.path.expanduser("~"),"Desktop",filename)
        pyautogui.screenshot(save_path)
        speak("Screenshot saved yo your desktop")
    elif 'lock' in cmd:
        speak("Locking computer")
        ctypes.windll.user32.LockWorkStation()
    elif 'time' in cmd:
        now  = datetime.datetime.now().strftime("%I:%M %p")
        speak(f"Its currently {now}")
    elif cmd.startswith(("google ","search ")) :
        query = cmd.replace("google ", "", 1).replace("search ", "", 1).strip()
        speak(f"Searching Google for {query}.")
        webbrowser.open("https://" + "www." + "google.com" + "/search?q=" + urllib.parse.quote(query))

    # H. Shutdown assistant
    elif "goodbye" in cmd or "shut down" in cmd:
        speak("Going offline. Goodbye!")
        os._exit(0)

    else:
        speak("Command not recognized.")
speak(f"Daily assistant ready.Say '{WAKE_WORD} followed by your command")
while True:
    heard = listen(duration=5)
    if not heard:
        continue
    if any(word in heard for word in EXIT_COMMANDS):
        speak("Going offline.Goodbye")
        os.exit(0)
    if heard.startswith(WAKE_WORD):
        clean_cmd = heard.replace(WAKE_WORD,"",1).strip()
        if clean_cmd:
            execute_command(clean_cmd)
        else:
            speak("YEs how can i help u ?")
            follow_up = listen(duration =5)
            if follow_up:
                execute_command(follow_up)


