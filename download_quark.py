#!/usr/bin/env python3
"""
Quark Cloud Drive Download Script
用于下载夸克网盘大文件（绕过 CLI 大小限制）
"""

import requests
import json
import sys
import os

def get_cookie():
    """从 config.json 读取 cookie"""
    with open('/mnt/vdd/wcc/kuake_cli/config.json', 'r') as f:
        config = json.load(f)
    return config['Quark']['access_tokens'][0]

def get_download_url(fid, cookie):
    """获取文件下载链接"""
    session = requests.Session()
    session.headers.update({
        'Cookie': cookie,
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) quark-cloud-drive/2.14.0 Chrome/100.0.4896.160 Electron/18.3.5.4 Safari/537.36',
        'Referer': 'https://drive.quark.cn',
        'Content-Type': 'application/json',
    })

    data = {"fids": [fid]}
    resp = session.post(
        "https://drive.quark.cn/1/clouddrive/file/download",
        json=data,
        timeout=30
    )

    print(f"Response status: {resp.status_code}")
    print(f"Response body (first 500 chars): {resp.text[:500]}")

    try:
        result = resp.json()
    except json.JSONDecodeError:
        print("Response is not JSON, might be HTML error page")
        return None

    print(f"API Response: {json.dumps(result, indent=2)[:500]}")

    # 检查是否有 task_id（异步任务）
    if result.get('data') and isinstance(result['data'], dict):
        task_id = result['data'].get('task_id')
        if task_id:
            print(f"Got task_id: {task_id}, polling for download URL...")
            return poll_task(session, task_id)

    # 检查是否有直接的 download_url
    if result.get('data') and isinstance(result['data'], list) and len(result['data']) > 0:
        url = result['data'][0].get('download_url')
        if url:
            return url

    return None

def poll_task(session, task_id):
    """轮询异步任务直到完成"""
    import time

    for i in range(120):  # 最多轮询 120 次，每次 2 秒，共 4 分钟
        time.sleep(2)

        params = {'task_id': task_id, 'retry_index': str(i)}
        resp = session.get(
            "https://drive.quark.cn/1/clouddrive/task",
            params=params,
            timeout=30
        )

        result = resp.json()
        data = result.get('data', {})
        status = data.get('status')

        print(f"Poll {i+1}: status={status}")

        if status == 2:  # 完成
            url = data.get('download_url')
            if not url and data.get('data'):
                url = data['data'][0].get('download_url') if isinstance(data['data'], list) else None
            if url:
                return url
            # 检查 task_resp
            task_resp = data.get('task_resp', {})
            if task_resp.get('data'):
                url = task_resp['data'][0].get('download_url')
                if url:
                    return url
        elif status == 3:  # 失败
            print(f"Task failed: {result}")
            return None

    print("Task polling timeout")
    return None

def download_file(url, dest_path, cookie):
    """下载文件"""
    import hashlib

    session = requests.Session()
    session.headers.update({
        'Cookie': cookie,
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    })

    # 支持断点续传
    start_pos = 0
    if os.path.exists(dest_path):
        start_pos = os.path.getsize(dest_path)
        session.headers['Range'] = f'bytes={start_pos}-'

    print(f"Downloading to: {dest_path}")
    if start_pos > 0:
        print(f"Resuming from byte {start_pos}")

    resp = session.get(url, stream=True, timeout=3600)
    total = int(resp.headers.get('content-length', 0)) + start_pos

    if resp.status_code not in (200, 206):
        print(f"Download failed: status {resp.status_code}")
        return False

    downloaded = start_pos
    md5_hash = hashlib.md5()

    with open(dest_path, 'ab') as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                md5_hash.update(chunk)
                downloaded += len(chunk)
                percent = (downloaded / total * 100) if total > 0 else 0
                print(f"\rProgress: {percent:.1f}% ({downloaded/1024/1024:.1f}MB / {total/1024/1024:.1f}MB)", end='', flush=True)

    print()
    print(f"Download complete. MD5: {md5_hash.hexdigest()}")
    return True

def main():
    if len(sys.argv) < 2:
        print("Usage: python download_quark.py <fid> [dest_path]")
        print("Example: python download_quark.py da531ce293574e81a9cfdf735f26e5b1 /mnt/vdd/wcc/Ader/data/MVTec.tar")
        sys.exit(1)

    fid = sys.argv[1]
    dest_path = sys.argv[2] if len(sys.argv) > 2 else fid + ".download"

    cookie = get_cookie()
    print(f"Getting download URL for fid: {fid}")

    url = get_download_url(fid, cookie)
    if not url:
        print("Failed to get download URL")
        sys.exit(1)

    print(f"Download URL: {url[:50]}...")

    if download_file(url, dest_path, cookie):
        print("SUCCESS!")
    else:
        print("FAILED!")
        sys.exit(1)

if __name__ == '__main__':
    main()
