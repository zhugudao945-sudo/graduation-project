import psutil, datetime

p = psutil.Process(30172)
print(f'Status: {p.status()}')
print(f'CPU times: {p.cpu_times()}')
print(f'Memory: {p.memory_info().rss / 1024**2:.0f} MB')
print(f'Num threads: {p.num_threads()}')

# Check children
try:
    children = p.children(recursive=True)
    print(f'Children: {len(children)}')
    for c in children[:5]:
        print(f'  {c.name()} status={c.status()} mem={c.memory_info().rss/1024**2:.0f}MB')
except:
    pass

# I/O
try:
    io = p.io_counters()
    print(f'IO: read={io.read_bytes/1024**2:.0f}MB write={io.write_bytes/1024**2:.0f}MB')
except:
    pass

print(f'Create time: {datetime.datetime.fromtimestamp(p.create_time())}')
print(f'Now: {datetime.datetime.now()}')
age = datetime.datetime.now() - datetime.datetime.fromtimestamp(p.create_time())
print(f'Age: {age}')
