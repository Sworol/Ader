import oss2
import sys

# 阿里云OSS配置
ACCESS_KEY_ID = 'LTAI5tHvC6XyifwRuiFciF7w'
ACCESS_KEY_SECRET = 'WKMuqreVR30CMBcW08biZib0iMOBE0'
BUCKET_NAME = 'ader-backup'
ENDPOINT = 'https://oss-cn-hangzhou.aliyuncs.com'

def create_bucket():
    try:
        print(f"正在连接到阿里云OSS...")
        auth = oss2.Auth(ACCESS_KEY_ID, ACCESS_KEY_SECRET)
        
        print(f"检查Bucket是否存在: {BUCKET_NAME}")
        bucket = oss2.Bucket(auth, ENDPOINT, BUCKET_NAME)
        
        try:
            bucket_info = bucket.get_bucket_info()
            print(f"✅ Bucket已存在: {BUCKET_NAME}")
            print(f"存储类型: {bucket_info.storage_class}")
            print(f"地域: {bucket_info.location}")
            return True
        except oss2.exceptions.NoSuchBucket:
            print(f"Bucket不存在，创建新Bucket: {BUCKET_NAME}")
        
        print(f"创建新Bucket: {BUCKET_NAME}")
        bucket.create_bucket(oss2.BUCKET_STORAGE_CLASS_STANDARD)
        
        print(f"✅ Bucket创建成功: {BUCKET_NAME}")
        print(f"存储类型: 标准存储")
        print(f"冗余类型: 本地冗余存储（LRS）")
        return True
        
    except oss2.exceptions.OssError as e:
        print(f"❌ OSS错误: {e.status} - {e.message}")
        return False
    except Exception as e:
        print(f"❌ 创建Bucket失败: {str(e)}")
        return False

if __name__ == '__main__':
    success = create_bucket()
    sys.exit(0 if success else 1)