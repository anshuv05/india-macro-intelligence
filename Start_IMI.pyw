"""Windows GUI launcher for India Macro Intelligence (Python 3.13 x64)."""
import os
import sys
import pathlib
import queue
import threading
import subprocess
import time
import socket
import urllib.request
import webbrowser
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = pathlib.Path(__file__).resolve().parent
ENV = ROOT / '.venv313_gui'
EXE = ENV / 'Scripts' / 'python.exe'
REQUIREMENTS = ['pandas>=2.2.3,<3', 'numpy>=2.1,<3', 'statsmodels>=0.14.5,<0.15', 'streamlit>=1.45,<2', 'plotly>=5.20,<7', 'requests>=2.31,<3', 'scikit-learn>=1.6,<2', 'openpyxl>=3.1,<4']
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
messages = queue.Queue()
process = None
busy = False
closing = threading.Event()


def run(args):
    global process
    if closing.is_set():
        raise RuntimeError('Cancelled')
    process = subprocess.Popen([str(x) for x in args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', creationflags=FLAGS)
    for line in process.stdout:
        messages.put(('log', line))
    code = process.wait()
    process = None
    if code:
        raise RuntimeError(f'Installation command failed (exit code {code}). See details below.')


def launch():
    global process
    try:
        if os.name != 'nt':
            raise RuntimeError('This launcher is for Windows.')
        if not (ROOT / 'app.py').exists() or not (ROOT / 'macro').is_dir():
            raise RuntimeError('Move Start_IMI.pyw into the extracted project folder, beside app.py, then open it again.')
        if sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
            raise RuntimeError(f'Opened using {sys.version.split()[0]} ({64 if sys.maxsize > 2**32 else 32}-bit). Use Open with > Python 3.13 (64-bit).')
        base = pathlib.Path(sys.executable).with_name('python.exe')
        if not base.exists():
            raise RuntimeError('Cannot locate python.exe beside the Python GUI interpreter.')
        if not EXE.exists():
            messages.put(('status', 'Creating isolated Python environment…'))
            run([base, '-m', 'venv', ENV])
        messages.put(('status', 'Checking and installing compatible packages…'))
        run([EXE, '-m', 'pip', 'install', '--disable-pip-version-check', '--only-binary=:all:', *REQUIREMENTS])
        run([EXE, '-c', 'import streamlit, pandas, numpy, statsmodels, plotly, requests, sklearn, openpyxl; print("All required libraries imported successfully.")'])
        if closing.is_set():
            return
        messages.put(('status', 'Starting India Macro Intelligence…'))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        log = (ROOT / 'imi_server.log').open('w', encoding='utf-8')
        try:
            process = subprocess.Popen([str(EXE), '-m', 'streamlit', 'run', str(ROOT/'app.py'), '--server.headless=true', '--server.address=127.0.0.1', f'--server.port={port}', '--browser.gatherUsageStats=false'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=FLAGS)
            for _ in range(120):
                if closing.is_set():
                    return
                if process.poll() is not None:
                    raise RuntimeError('Dashboard stopped. See imi_server.log in the project folder.')
                try:
                    with urllib.request.urlopen(url+'/_stcore/health', timeout=1) as response:
                        if response.status == 200:
                            messages.put(('ready', url))
                            break
                except OSError:
                    time.sleep(.5)
            else:
                process.terminate()
                raise RuntimeError('Dashboard did not respond. See imi_server.log in the project folder.')
            code = process.wait()
            if not closing.is_set():
                messages.put(('error', f'Dashboard stopped (exit {code}). See imi_server.log.'))
        finally:
            log.close()
    except Exception as e:
        if not closing.is_set():
            messages.put(('error', str(e)))


def start():
    global busy
    if busy:
        return
    busy = True
    start_button.config(state='disabled')
    browser_button.config(state='disabled')
    progress.start(12)
    threading.Thread(target=launch, daemon=True).start()


def close():
    closing.set()
    if process is not None and process.poll() is None:
        process.terminate()
    window.destroy()


def poll():
    global busy
    while not messages.empty():
        kind, value = messages.get()
        if kind == 'log':
            details.insert('end', value)
            details.see('end')
        elif kind == 'status':
            status.set(value)
        elif kind == 'ready':
            progress.stop()
            status.set('Dashboard running. Keep this window open.')
            browser_button.config(state='normal', command=lambda u=value: webbrowser.open(u))
            webbrowser.open(value)
        elif kind == 'error':
            busy = False
            progress.stop()
            status.set('Could not complete setup. See details.')
            details.insert('end', '\nERROR: '+value+'\n')
            details.see('end')
            start_button.config(state='normal')
            browser_button.config(state='disabled')
            messagebox.showerror('India Macro Intelligence', value)
    window.after(150, poll)

window = tk.Tk()
window.title('India Macro Intelligence — Launcher')
window.geometry('680x460')
window.minsize(540, 350)
frame = ttk.Frame(window, padding=18)
frame.pack(fill='both', expand=True)
ttk.Label(frame, text='India Macro Intelligence', font=('Segoe UI', 19, 'bold')).pack(anchor='w')
ttk.Label(frame, text='Python 3.13 • One-click setup and dashboard', font=('Segoe UI', 10)).pack(anchor='w', pady=(2, 14))
status = tk.StringVar(value='Click Install / Start Dashboard to begin.')
ttk.Label(frame, textvariable=status, wraplength=580).pack(anchor='w')
progress = ttk.Progressbar(frame, mode='indeterminate')
progress.pack(fill='x', pady=10)
buttons = ttk.Frame(frame)
buttons.pack(fill='x', pady=(0, 10))
start_button = ttk.Button(buttons, text='Install / Start Dashboard', command=start)
start_button.pack(side='left')
browser_button = ttk.Button(buttons, text='Open Dashboard', state='disabled')
browser_button.pack(side='left', padx=8)
ttk.Button(buttons, text='Exit', command=close).pack(side='right')
ttk.Label(frame, text='Installation details').pack(anchor='w')
log_frame = ttk.Frame(frame)
log_frame.pack(fill='both', expand=True, pady=(5, 0))
details = tk.Text(log_frame, wrap='word', font=('Consolas', 9), height=10)
scroll = ttk.Scrollbar(log_frame, command=details.yview)
details.configure(yscrollcommand=scroll.set)
scroll.pack(side='right', fill='y')
details.pack(side='left', fill='both', expand=True)
window.protocol('WM_DELETE_WINDOW', close)
window.after(150, poll)
window.mainloop()
