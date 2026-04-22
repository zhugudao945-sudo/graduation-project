import os, re, datetime

# Find the terminal file for PID 30172
terminals = r'C:\Users\29849\.cursor\projects\C-Users-29849-AppData-Local-Temp-699608ff-bf64-4c8f-9f82-10fe576fc4bb\terminals'
if os.path.exists(terminals):
    files = {}
    for f in os.listdir(terminals):
        fp = os.path.join(terminals, f)
        if os.path.isfile(fp):
            files[f] = os.path.getmtime(fp)
    latest = max(files, key=files.get)
    fp = os.path.join(terminals, latest)
    mtime = datetime.datetime.fromtimestamp(files[latest])
    print(f'Latest terminal: {latest} (mtime={mtime})')
    try:
        with open(fp, 'r', encoding='utf-8', errors='replace') as fh:
            lines = fh.readlines()
        print(f'Total lines: {len(lines)}')
        for line in lines[-15:]:
            print(line.rstrip())
    except Exception as e:
        print(f'Error: {e}')
