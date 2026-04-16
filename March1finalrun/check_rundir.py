#!/usr/bin/env python3
from config import RUN_DIR
import os

print(f'RUN_DIR: {RUN_DIR}')
print(f'RUN_DIR type: {type(RUN_DIR)}')
print(f'RUN_DIR exists: {RUN_DIR.exists()}')

if RUN_DIR.exists():
    print(f'Contents of RUN_DIR:')
    for item in RUN_DIR.iterdir():
        item_type = "dir" if item.is_dir() else "file"
        print(f'  {item.name} ({item_type})')
else:
    print('RUN_DIR does not exist')
