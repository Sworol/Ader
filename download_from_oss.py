import oss2
import os
import sys

# 阿里云OSS配置
ACCESS_KEY_ID = 'LTAI5tHvC6XyifwRuiFciF7w'
ACCESS_KEY_SECRET = 'WKMuqreVR30CMBcW08biZib0iMOBE0'
BUCKET_NAME = 'ader'
ENDPOINT = 'https://oss-cn-hangzhou.aliyuncs.com'

# 文件配置
REMOTE_FILE = 'ader_env.tar.gz'
LOCAL_FILE = '/root/ader_env_downloaded.tar.gz'

def download_file():
    try:
        print(f"正在连接到阿里云OSS...")
        auth = oss2.Auth(ACCESS_KEY_ID, ACCESS_KEY_SECRET)
        bucket = oss2.Bucket(auth, ENDPOINT, BUCKET_NAME)
        
        print(f"检查远程文件: {REMOTE_FILE}")
        if not bucket.object_exists(REMOTE_FILE):
            print(f"错误: 远程文件不存在 {REMOTE_FILE}")
            return False
        
        # 获取文件信息
        meta = bucket.get_object_meta(REMOTE_FILE)
        file_size = int(meta.headers.get('Content-Length', 0))
        print(f"文件大小: {file_size / (1024*1024*1024):.2f} GB")
        
        print(f"开始下载到 {LOCAL_FILE}...")
        bucket.get_object_to_file(REMOTE_FILE, LOCAL_FILE)
        
        print(f"✅ 下载成功!")
        print(f"文件已保存到: {LOCAL_FILE}")
        
        # 验证文件
        if os.path.exists(LOCAL_FILE):
            downloaded_size = os.path.getsize(LOCAL_FILE)
            print(f"下载文件大小: {downloaded_size / (1024*1024*1024):.2f} GB")
            if downloaded_size == file_size:
                print(f"✅ 文件大小验证通过!")
            else:
                print(f"⚠️ 文件大小不匹配: {file_size} vs {downloaded_size}")
        
        return True
        
    except oss2.exceptions.OssError as e:
        print(f"❌ OSS错误: {e.status} - {e.message}")
        return False
    except Exception as e:
        print(f"❌ 下载失败: {str(e)}")
        return False

if __name__ == '__main__':
    success = download_file()
    sys.exit(0 if success else 1)