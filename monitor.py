# key functions:
# 1. recieve the alive message from the servise, if not receive, send a notification email
# 2. send a daily digest email to notify this process is running


# implemetation:
# 1. Global Variable to store the last time received the alive message
# 2. Thread 1 to listen to the alive message from the service
# 3. Thread 2 to send the notification email if the last time received the alive message is more than 45 minutes
# 4. Thread 3 to send the daily digest email to notify this process is running


import smtplib
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
import socket
import collections
from datetime import datetime, timedelta
import pytz


SMTP_SERVER = "smtp.qq.com"  # 
SMTP_PORT = 587  # SMTP 端口
EMAIL_SENDER = "1926507843@qq.com"  # 你的邮箱
EMAIL_PASSWORD = "zmhtwcjnvgunbbbd"  # 你的邮箱密码
EMAIL_RECEIVER = "221820288@smail.nju.edu.cn"  # 接收提醒的邮箱

# 
ALIVE_MESSAGE_PORT = 17973

last_alive_message_time = time.time()  # time stamp, data type: float

# DDOS防护配置
MAX_CONNECTIONS = 10  # 最大同时连接数
CONNECTION_TIMEOUT = 30  # 连接超时时间（秒）
RATE_LIMIT_WINDOW = 60  # 频率限制时间窗口（秒）
MAX_REQUESTS_PER_IP = 5  # 每个IP在时间窗口内的最大请求数

# 连接管理
active_connections = 0
connection_lock = threading.Lock()
ip_request_counts = collections.defaultdict(list)  # IP请求计数


def check_rate_limit(ip_address):
    """检查IP请求频率限制"""
    current_time = time.time()
    
    # 清理过期的请求记录
    ip_request_counts[ip_address] = [
        req_time for req_time in ip_request_counts[ip_address]
        if current_time - req_time < RATE_LIMIT_WINDOW
    ]
    
    # 检查是否超过限制
    if len(ip_request_counts[ip_address]) >= MAX_REQUESTS_PER_IP:
        return False
    
    # 记录当前请求
    ip_request_counts[ip_address].append(current_time)
    return True


def handle_client(client_socket, address):
    """Handle messages from a connected client with DDOS protection"""
    global active_connections
    
    try:
        # 设置连接超时
        client_socket.settimeout(CONNECTION_TIMEOUT)
        
        # 检查IP频率限制
        ip_address = address[0]
        if not check_rate_limit(ip_address):
            print(f"Rate limit exceeded for IP {ip_address}")
            client_socket.send(b"Rate limit exceeded")
            return
        
        # 限制消息接收次数，防止无限循环
        max_messages = 10
        message_count = 0
        
        while message_count < max_messages:
            try:
                # Receive data from client
                data = client_socket.recv(1024)
                if not data:
                    break
                    
                message = data.decode('utf-8')
                message_count += 1

                if message == "Server is running":
                    global last_alive_message_time
                    last_alive_message_time = time.time()
                    # Send a response back
                    response = f"Received"
                    client_socket.send(response.encode('utf-8'))
                    print(f"Received from {address}: {message}")
                    break  # 收到预期消息后断开连接
                else:
                    print(f"Received from {address} but not the expected message: {message}")
                    # 发送错误响应
                    client_socket.send(b"Invalid message")
                    
            except socket.timeout:
                print(f"Timeout for client {address}")
                break
            except Exception as e:
                print(f"Error receiving data from {address}: {e}")
                break
            
    except Exception as e:
        print(f"Error handling client {address}: {e}")
    finally:
        with connection_lock:
            active_connections -= 1
        client_socket.close()
        print(f"Connection closed for {address}")


def start_tcp_server(host, port):
    global active_connections
    
    try:
        # Create a TCP socket
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        
        # Allow socket reuse
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        # 设置socket选项以提高性能
        server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        
        # Bind to the address and port
        server_socket.bind((host, port))
        
        # Listen for incoming connections
        server_socket.listen(5)  # Max 5 pending connections
        print(f"Server listening on {host}:{port} with DDOS protection enabled")
        
        while True:
            try:
                # Accept a client connection
                client_socket, address = server_socket.accept()
                
                # 检查连接数限制
                with connection_lock:
                    if active_connections >= MAX_CONNECTIONS:
                        print(f"Connection limit reached, rejecting {address}")
                        client_socket.send(b"Server busy, try again later")
                        client_socket.close()
                        continue
                    active_connections += 1
                
                print(f"Connection from {address} (active: {active_connections})")
                
                # Handle client in a separate thread
                client_thread = threading.Thread(
                    target=handle_client, 
                    args=(client_socket, address)
                )
                client_thread.daemon = True
                client_thread.start()
                
            except Exception as e:
                print(f"Error accepting connection: {e}")
                continue
            
    except Exception as e:
        print(f"Server error: {e}")
    finally:
        server_socket.close()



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
        print(f'message sent: body = {body}')
    except Exception as e:
        print(f"邮件发送失败：{e}")


def check_service_status():
    """检查服务状态"""
    # 检查最后收到alive消息的时间
    while True:
        current_time = time.time()
        time_since_last_message = current_time - last_alive_message_time
        
        # 如果超过45分钟没有收到消息，认为服务异常
        if time_since_last_message > 45 * 60:
            send_email("服务状态异常", "服务状态异常，请检查服务是否正常运行")

        time.sleep(60 * 5)
    

def send_daily_digest():
    """Calculate and wait until next 10:00 AM UTC+8"""
     # Set timezone
    tz = pytz.timezone('Asia/Shanghai')

    first_start = True

    def my_action():
        send_email("Server is running normally", "Server is running normally, no need to worry")
    
    while True:
        # Get current time in UTC+8
        now = datetime.now(tz)
        
        # Calculate next 10:00 AM
        next_10am = now.replace(hour=10, minute=0, second=0, microsecond=0)
        
        # If we've passed 10 AM today, schedule for tomorrow
        if now.time() > next_10am.time():
            next_10am += timedelta(days=1)
        
        # Calculate seconds to wait
        wait_seconds = (next_10am - now).total_seconds()
        
        print(f"Current time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        print(f"Next execution: {next_10am.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        print(f"Waiting {wait_seconds:.0f} seconds...")
        
        # Wait until the target time
        time.sleep(wait_seconds)
        # Execute the action
        if not first_start:
            my_action()
        first_start = False
        # Wait a bit to avoid immediate re-execution
        time.sleep(60)



if __name__ == "__main__":
    # monitor_services()

    # send_email("Test Function", "Email received, function works")  # test finished
    thread0 = threading.Thread(target=start_tcp_server, args=("0.0.0.0", 17973))
    thread0.daemon = True
    thread0.start()

    thread1 = threading.Thread(target=check_service_status)
    thread2 = threading.Thread(target=send_daily_digest)
    thread1.daemon = True
    thread2.daemon = True
    thread1.start()
    thread2.start()

    thread0.join()
    thread1.join()
    thread2.join()