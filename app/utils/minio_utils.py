import json

from minio import Minio

from app.conf.minio_config import minio_config
# 登录
minio_client = Minio(endpoint=minio_config.endpoint,
                     access_key=minio_config.access_key,
                     secret_key=minio_config.secret_key,
                     secure=minio_config.secure)

# 创建一个桶 没有则创建
if not minio_client.bucket_exists(minio_config.bucket_name):
    minio_client.make_bucket(minio_config.bucket_name)
#     给桶设置权限
    bucket_policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"AWS": ["*"]},  # *表示所有匿名用户（S3兼容标识）
            "Action": ["s3:GetObject"],  # 仅授权文件获取/访问操作
            "Resource": [f"arn:aws:s3:::{minio_config.bucket_name}/*"]
        }]
    }
    minio_client.set_bucket_policy(minio_config.bucket_name, json.dumps(bucket_policy))




def get_minio_client():
    return minio_client
