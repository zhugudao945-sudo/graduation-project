import psutil, datetime, os
found = False
for p in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
    try:
        cmd = ' '.join(p.info['cmdline'] or [])
        if 'gas_optimize_v9' in cmd or 'gas_optimize' in cmd:
            age = datetime.datetime.now() - datetime.datetime.fromtimestamp(p.info['create_time'])
            print(f'PID={p.info["pid"]} age={age} cmd={cmd[:120]}')
            found = True
    except:
        pass
if not found:
    print('No gas_optimize process found')
    # Check model folder modification
    folder = r'E:\毕设\outputs\20260421_131131\data_predict_gas9'
    if os.path.exists(folder):
        files = sorted(os.listdir(folder), key=lambda f: os.path.getmtime(os.path.join(folder, f)))
        for f in files[-3:]:
            fp = os.path.join(folder, f)
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fp))
            print(f'  {f} -> {mtime}')
