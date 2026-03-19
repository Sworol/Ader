#!/usr/bin/env python3
"""
Quark Cloud Drive Download Script - 直接下载分享文件
不转存，直接从分享链接获取下载 URL
"""

import requests
import json
import os
import sys

def get_cookie():
    """从 config.json 读取 cookie"""
    with open('/mnt/vdd/wcc/kuake_cli/config.json', 'r') as f:
        config = json.load(f)
    return config['Quark']['access_tokens'][0]

def download_from_share(share_id, dest_path, cookie):
    """直接从分享链接下载文件"""

    session = requests.Session()
    session.headers.update({
        'Cookie': cookie,
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) quark-cloud-drive/2.14.0 Chrome/100.0.4896.160 Electron/18.3.5.4 Safari/537.36',
        'Referer': 'https://drive.quark.cn',
        'Content-Type': 'application/json',
    })

    # 1. 获取 stoken
    print("Step 1: Getting stoken...")
    url = f"https://drive.quark.cn/1/clouddrive/share/sharepage/token"
    resp = session.post(url, json={'pwd_id': share_id})
    result = resp.json()
    print(f"Token: {json.dumps(result, indent=2)[:200]}")

    if not result.get('data') or not result['data'].get('stoken'):
        print("Failed to get stoken")
        return False

    stoken = result['data']['stoken']
    print(f"Got stoken: {stoken[:30]}...")

    # 2. 获取分享文件列表
    print("Step 2: Getting file list...")
    url = f"https://drive.quark.cn/1/clouddrive/share/sharepage/detail?pwd_id={share_id}&stoken={stoken}"
    resp = session.get(url)
    result = resp.json()
    print(f"File list: {json.dumps(result, indent=2)[:300]}")

    if not result.get('data') or not result['data'].get('list'):
        print("Failed to get file list")
        return False

    file_info = result['data']['list'][0]
    file_fid = file_info['fid']
    file_name = file_info['file_name']
    file_size = file_info['size']
    print(f"File: {file_name}, Size: {file_size/1024/1024:.1f}MB, FID: {file_fid}")

    # 3. 获取分享下载链接
    print("Step 3: Getting download URL from share...")
    url = f"https://drive.quark.cn/1/clouddrive/share/sharepage/download"
    data = {
        'fid': file_fid,
        'pwd_id': share_id,
        'stoken': stoken,
    }
    resp = session.post(url, json=data)
    result = resp.json()
    print(f"Download response: {json.dumps(result, indent=2)[:500]}")

    # 检查是否有 download_url
    download_url = None
    if result.get('data'):
        # 异步任务
        if result['data'].get('task_id'):
            task_id = result['data']['task_id']
            print(f"Async task_id: {task_id}, polling...")

            # 轮询任务
            for i in range(120):
                import time
                time.sleep(2)
                url = f"https://drive.quark.cn/1/clouddrive/task?task_id={task_id}&retry_index={i}"
                resp = session.get(url)
                task_result = resp.json()
                print(f"Poll {i+1}: {json.dumps(task_result, indent=2)[:200]}")

                if task_result.get('data', {}).get('status') == 2:
                    if task_result['data'].get('download_url'):
                        download_url = task_result['data']['download_url']
                        break
                    # 检查嵌套结构
                    if task_result['data'].get('data', [{}])[0].get('download_url'):
                        download_url = task_result['data']['data'][0]['download_url']
                        break
            else:
                print("Task polling timeout")
                return False
        # 同步下载
        elif isinstance(result['data'], list) and len(result['data']) > 0:
            download_url = result['data'][0].get('download_url')
        # 检查 data.data 结构
        elif isinstance(result['data'], dict) and result['data'].get('data'):
            if isinstance(result['data']['data'], list) and len(result['data']['data']) > 0:
                download_url = result['data']['data'][0].get('download_url')

    if not download_url:
        print("Failed to get download URL")
        return False

    print(f"Download URL: {download_url[:80]}...")

    # 4. 下载文件
    print(f"Step 4: Downloading to {dest_path}...")

    # 支持断点续传
    start_pos = 0
    if os.path.exists(dest_path):
        start_pos = os.path.getsize(dest_path)
        print(f"Resuming from byte {start_pos}")

    dl_session = requests.Session()
    dl_session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    })
    if start_pos > 0:
        dl_session.headers['Range'] = f'bytes={start_pos}-'

    resp = dl_session.get(download_url, stream=True, timeout=3600)
    total = int(resp.headers.get('content-length', 0)) + start_pos

    if resp.status_code not in (200, 206):
        print(f"Download failed: status {resp.status_code}")
        return False

    downloaded = start_pos
    with open(dest_path, 'ab') as f:
        for chunk in resp.iter_content(chunk_size=8*1024*1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                percent = (downloaded / total * 100) if total > 0 else 0
                print(f"\rProgress: {percent:.1f}% ({downloaded/1024/1024:.1f}MB / {total/1024/1024:.1f}MB)", end='', flush=True)

    print()
    print("Download complete!")
    return True

def main():
    # 分享链接：https://pan.quark.cn/s/838f07ddb33a
    share_id = "838f07ddb33a"
    dest_path = "/mnt/vdd/wcc/Ader/data/MVTec.tar"

    cookie = get_cookie()

    if download_from_share(share_id, dest_path, cookie):
        print("SUCCESS!")
    else:
        print("FAILED!")
        sys.exit(1)

if __name__ == '__main__':
    main()
