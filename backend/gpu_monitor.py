import smtplib
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pynvml

# 配置你的邮箱信息
SMTP_SERVER = "smtp.exmail.qq.com"  # 
SMTP_PORT = 587  # SMTP 端口
EMAIL_SENDER = "211820025@smail.nju.edu.cn"  # 你的邮箱
EMAIL_PASSWORD = "your_password"  # 你的邮箱密码
EMAIL_RECEIVER = "Ethan.Shiong@outlook.com"  # 接收提醒的邮箱

# 设定 GPU 低占用的阈值（单位：百分比）
GPU_USAGE_THRESHOLD = 30  # 如果 GPU 使用率低于 10%，就发送提醒
CHECK_INTERVAL = 300  # 每 300 秒（5 分钟）检查一次

def send_email(subject, body):
    """发送邮件"""
    try:
        msg = MIMEMultipart()
        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECEIVER
        msg["Subject"] = subject

        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()  # 开启加密传输
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())
        server.quit()

        print("提醒邮件已发送！")
    except Exception as e:
        print(f"邮件发送失败：{e}")

def get_gpu_usage():
    """获取所有 GPU 的占用率"""
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    gpu_usages = []

    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        gpu_usages.append(utilization.gpu)  # 获取 GPU 使用率

    pynvml.nvmlShutdown()
    return gpu_usages

def monitor_gpu():
    """持续监测 GPU 使用率"""
    while True:
        gpu_usages = get_gpu_usage()
        print(f"当前 GPU 占用率: {gpu_usages}")

        if all(usage < GPU_USAGE_THRESHOLD for usage in gpu_usages):
            subject = "服务状态预警：GPU 低占用"
            body = f"⚠ GPU 低占用警告。 GPU 低于 {GPU_USAGE_THRESHOLD}%！当前占用率: {gpu_usages}"
            send_email(subject, body)

        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    monitor_gpu()
