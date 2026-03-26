#!/usr/bin/env python3
import os
import time
import glob
import subprocess
import threading
import signal
import sys
from datetime import datetime

class InteractiveMP4Player:
    def __init__(self):
        self.watch_folder = os.getcwd()
        self.monitoring = True
        self.current_video = None
        self.vlc_process = None
        self.video_list = []
        self.current_index = 0
        
    def find_videos(self, limit=10):
        """Находит последние N видео"""
        mp4_files = glob.glob(os.path.join(self.watch_folder, "*.mp4"))
        
        if not mp4_files:
            return []
            
        # Сортируем по времени создания (новые сначала)
        mp4_files.sort(key=os.path.getctime, reverse=True)
        return mp4_files[:limit]  # Берем только последние N
        
    def get_video_info(self, video_path):
        """Получает информацию о видео"""
        filename = os.path.basename(video_path)
        file_size = os.path.getsize(video_path) / (1024 * 1024)
        file_time = datetime.fromtimestamp(os.path.getctime(video_path))
        
        episode_num = "?"
        if "episode-" in filename:
            try:
                episode_num = filename.split("episode-")[1].split(".")[0]
            except:
                pass
                
        return {
            'filename': filename,
            'episode': episode_num,
            'size_mb': file_size,
            'created': file_time,
            'path': video_path
        }
        
    def kill_vlc(self):
        """Останавливает текущий VLC процесс"""
        if self.vlc_process and self.vlc_process.poll() is None:
            try:
                # Отправляем сигнал всей группе процессов
                os.killpg(os.getpgid(self.vlc_process.pid), signal.SIGTERM)
                self.vlc_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.vlc_process.pid), signal.SIGKILL)
            except Exception as e:
                print(f"⚠️ Не удалось корректно остановить плеер: {e}")
                
    def play_video_window(self, video_path, window_size="50%"):
        """Запускает видео в окне (не полноэкранном)"""
        self.kill_vlc()
        
        try:
            # Команды для разных плееров с оконным режимом
            players_commands = [
                # VLC в маленьком окне с повтором
                ['vlc', '--loop', '--width=640', '--height=480', 
                 '--video-x=100', '--video-y=100', video_path],
                # MPV в маленьком окне
                ['mpv', '--loop=inf', '--geometry=640x480+100+100', video_path],
                # Простой VLC без полноэкранного режима
                ['vlc', '--loop', video_path],
                # MPlayer в окне
                ['mplayer', '-loop', '0', '-geometry', '640x480+100+100', video_path]
            ]
            
            for cmd in players_commands:
                try:
                    self.vlc_process = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL, 
                        stderr=subprocess.DEVNULL,
                        preexec_fn=os.setsid  # <-- Вот ключевое изменение
                    )
                    return True
                except FileNotFoundError:
                    continue
                    
            print("❌ Видеоплеер не найден!")
            return False
            
        except Exception as e:
            print(f"❌ Ошибка запуска: {e}")
            return False
            
    def show_video_list(self):
        """Показывает список последних видео"""
        print("\n" + "="*60)
        print("🎬 ПОСЛЕДНИЕ ВИДЕО:")
        print("="*60)
        
        for i, video_path in enumerate(self.video_list):
            info = self.get_video_info(video_path)
            marker = "▶️" if i == self.current_index else "  "
            print(f"{marker} {i+1}. Эпизод {info['episode']} | {info['size_mb']:.1f}MB | {info['created'].strftime('%H:%M:%S')}")
            if i == self.current_index:
                print(f"     📁 {info['filename']}")
                
        print("="*60)
        
    def show_controls(self):
        """Показывает доступные команды"""
        print("\n🎮 УПРАВЛЕНИЕ:")
        print("  [Enter] - играть текущее видео")
        print("  [n]     - следующее видео")
        print("  [p]     - предыдущее видео") 
        print("  [1-9]   - выбрать видео по номеру")
        print("  [r]     - обновить список")
        print("  [s]     - остановить видео")
        print("  [q]     - выход")
        print("  [h]     - показать помощь")
        
    def update_video_list(self):
        """Обновляет список видео"""
        new_list = self.find_videos(10)  # Последние 10 видео
        
        if new_list != self.video_list:
            self.video_list = new_list
            if self.video_list:
                # Проверяем, появилось ли новое видео
                if len(new_list) > 0 and (not self.current_video or new_list[0] != self.current_video):
                    print(f"\n🆕 Обнаружено новое видео!")
                    self.current_index = 0  # Переключаемся на самое новое
                    self.current_video = new_list[0]
                    
                    # Автоматически запускаем новое видео
                    info = self.get_video_info(new_list[0])
                    print(f"🚀 Автозапуск эпизода {info['episode']}...")
                    if self.play_video_window(new_list[0]):
                        print(f"✅ Новое видео запущено автоматически!")
                    else:
                        print(f"❌ Не удалось запустить новое видео")
                    
                    return True
        return False
        
    def play_current(self):
        """Играет текущее выбранное видео"""
        if not self.video_list:
            print("❌ Видео не найдены")
            return
            
        if 0 <= self.current_index < len(self.video_list):
            video_path = self.video_list[self.current_index]
            self.current_video = video_path
            info = self.get_video_info(video_path)
            
            print(f"\n▶️ Запускаю эпизод {info['episode']} в окне...")
            if self.play_video_window(video_path):
                print(f"✅ Видео запущено!")
            else:
                print(f"❌ Не удалось запустить")
                
    def next_video(self):
        """Переключение на следующее видео"""
        if self.video_list and self.current_index < len(self.video_list) - 1:
            self.current_index += 1
            print(f"⏭️ Переключение на видео {self.current_index + 1}")
            
    def prev_video(self):
        """Переключение на предыдущее видео"""
        if self.video_list and self.current_index > 0:
            self.current_index -= 1
            print(f"⏮️ Переключение на видео {self.current_index + 1}")
            
    def select_video(self, number):
        """Выбор видео по номеру"""
        if self.video_list and 1 <= number <= len(self.video_list):
            self.current_index = number - 1
            print(f"🎯 Выбрано видео {number}")
        else:
            print(f"❌ Видео с номером {number} не найдено")
            
    def monitor_in_background(self):
        """Фоновый мониторинг новых видео"""
        while self.monitoring:
            try:
                if self.update_video_list():
                    self.show_video_list()
                time.sleep(3)  # Проверяем каждые 3 секунды
            except:
                time.sleep(3)
                
    def interactive_mode(self):
        """Интерактивный режим управления"""
        print("🎯 Интерактивный MP4 плеер")
        print(f"📁 Папка: {self.watch_folder}")
        print("⏹️ Для выхода введите 'q'")
        
        # Запускаем фоновый мониторинг
        monitor_thread = threading.Thread(target=self.monitor_in_background, daemon=True)
        monitor_thread.start()
        
        # Начальная загрузка
        self.update_video_list()
        
        if not self.video_list:
            print("❌ MP4 файлы не найдены!")
            return
            
        # Автоматически запускаем последнее видео при старте
        if self.video_list:
            print("🚀 Автозапуск последнего видео...")
            self.play_current()
            
        self.show_video_list()
        self.show_controls()
        
        while self.monitoring:
            try:
                command = input("\n🎮 Команда: ").strip().lower()
                
                if command == 'q':
                    break
                elif command == '' or command == 'enter':
                    self.play_current()
                elif command == 'n':
                    self.next_video()
                    self.show_video_list()
                elif command == 'p':
                    self.prev_video()
                    self.show_video_list()
                elif command == 'r':
                    self.update_video_list()
                    self.show_video_list()
                    print("🔄 Список обновлен")
                elif command == 's':
                    self.kill_vlc()
                    print("⏹️ Видео остановлено")
                elif command == 'h':
                    self.show_controls()
                elif command.isdigit():
                    self.select_video(int(command))
                    self.show_video_list()
                else:
                    print("❓ Неизвестная команда. Введите 'h' для помощи")
                    
            except KeyboardInterrupt:
                break
            except EOFError:
                break
                
    def stop(self):
        """Останавливает плеер"""
        print("\n🛑 Остановка...")
        self.monitoring = False
        self.kill_vlc()
        print("✅ Плеер остановлен")

def signal_handler(sig, frame):
    """Обработчик для корректного завершения"""
    player.stop()
    sys.exit(0)

def main():
    global player
    
    if len(sys.argv) > 1:
        watch_folder = sys.argv[1]
        if os.path.isdir(watch_folder):
            os.chdir(watch_folder)
        else:
            print(f"❌ Папка не найдена: {watch_folder}")
            return
    
    player = InteractiveMP4Player()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        player.interactive_mode()
    except KeyboardInterrupt:
        pass
    finally:
        player.stop()

if __name__ == "__main__":
    main()
