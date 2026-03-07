import oss2
import os
import sys
import time

# 阿里云OSS配置
ACCESS_KEY_ID = 'LTAI5tHvC6XyifwRuiFciF7w'
ACCESS_KEY_SECRET = 'WKMuqreVR30CMBcW08biZib0iMOBE0'
BUCKET_NAME = 'ader'
ENDPOINT = 'https://oss-cn-hangzhou.aliyuncs.com'

# 文件配置
LOCAL_FILE = '/root/ader_env.tar.gz'
REMOTE_FILE = 'ader_env.tar.gz'

class ProgressPercentage:
    def __init__(self, filename, filesize):
        self._filename = filename
        self._size = filesize
        self._seen_so_far = 0
        self._start_time = time.time()

    def __call__(self, consumed_bytes, total_bytes):
        self._seen_so_far = consumed_bytes
        percentage = (self._seen_so_far / self._size) * 100
        elapsed_time = time.time() - self._start_time
        speed = self._seen_so_far / (1024 * 1024 * elapsed_time) if elapsed_time > 0 else 0
        remaining_time = (self._size - self._seen_so_far) / (speed * 1024 * 1024) if speed > 0 else 0
        
        sys.stdout.write(
            f"\r上传进度: {self._seen_so_far / (1024*1024*1024):.2f}GB / {self._size / (1024*1024*1024):.2f}GB "
            f"({percentage:.2f}%) | 速度: {speed:.2f}MB/s | 剩余时间: {remaining_time:.0f}s"
        )
        sys.stdout.flush()

def upload_file():
    try:
        print(f"正在连接到阿里云OSS...")
        auth = oss2.Auth(ACCESS_KEY_ID, ACCESS_KEY_SECRET)
        bucket = oss2.Bucket(auth, ENDPOINT, BUCKET_NAME)
        
        print(f"检查本地文件: {LOCAL_FILE}")
        if not os.path.exists(LOCAL_FILE):
            print(f"错误: 文件不存在 {LOCAL_FILE}")
            return False
        
        file_size = os.path.getsize(LOCAL_FILE)
        print(f"文件大小: {file_size / (1024*1024*1024):.2f} GB")
        
        print(f"开始上传到 {BUCKET_NAME}/{REMOTE_FILE}...")
        
        progress_callback = ProgressPercentage(LOCAL_FILE, file_size)
        bucket.put_object_from_file(REMOTE_FILE, LOCAL_FILE, progress_callback=progress_callback)
        
        print(f"\n✅ 上传成功!")
        print(f"文件已保存到: {BUCKET_NAME}/{REMOTE_FILE}")
        return True
        
    except oss2.exceptions.OssError as e:
        print(f"\n❌ OSS错误: {e.status} - {e.message}")
        return False
    except Exception as e:
        print(f"\n❌ 上传失败: {str(e)}")
        return False

if __name__ == '__main__':
    success = upload_file()
    sys.exit(0 if success else 1)