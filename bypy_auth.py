#!/usr/bin/env python3
"""bypy 授权和下载脚本"""

import requests
import json
import sys

# 授权码
AUTH_CODE = "c492b63b61134ef72d753395cb40272d"

# bypy 的客户端 ID
CLIENT_ID = "q8WE4EpCsau1oS0MplgMKNBn"
CLIENT_SECRET = "pm371h8C9K0GgXkOyWq6z3dN"  # bypy 的默认密钥

def get_access_token(auth_code):
    """使用授权码获取 access_token"""
    url = "https://openapi.baidu.com/oauth/2.0/token"
    params = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "redirect_uri": "oob"
    }

    resp = requests.get(url, params=params, timeout=30)
    result = resp.json()

    print(f"Token response: {json.dumps(result, indent=2)}")

    if "access_token" in result:
        return result["access_token"]
    else:
        print(f"Error: {result.get('error_description', 'Unknown error')}")
        return None

def save_token(token):
    """保存 token 到 bypy 配置文件"""
    import os

    config_dir = os.path.expanduser("~/.bypy")
    os.makedirs(config_dir, exist_ok=True)

    token_file = os.path.join(config_dir, "bypy.json")

    token_data = {
        "access_token": token,
        "refresh_token": "",
        "token_type": "Bearer",
        "expires_in": 31536000  # 1 年
    }

    with open(token_file, "w") as f:
        json.dump(token_data, f, indent=2)

    print(f"Token saved to {token_file}")

def main():
    print("获取 access_token...")
    token = get_access_token(AUTH_CODE)

    if token:
        save_token(token)
        print("授权成功!")

        # 测试授权
        import os
        os.system("/home/wuchengcheng1/.local/bin/bypy info")
    else:
        print("授权失败!")
        sys.exit(1)

if __name__ == "__main__":
    main()
