import time

class AnalysisTimer:
    def __init__(self):
        self.total_data = 0
        self.total_time = 0.0

    def start(self):
        self._start_time = time.time()

    def stop(self):
        elapsed = time.time() - self._start_time
        self.total_time += elapsed
        self.total_data += 1
        return elapsed

    def report(self):
        if self.total_data == 0:
            print("İşlenecek fotoğraf bulunamadı.")
            return

        avg_time = self.total_time / self.total_data

        # Toplam süreyi gün, saat, dakika, saniye olarak hesapla
        total_seconds = int(self.total_time)
        days = total_seconds // 86400
        hours = (total_seconds % 86400) // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60

        print(f"\nToplam analiz edilen fotoğraf sayısı: {self.total_data}")
        print(f"Toplam geçen süre: {days} gün, {hours} saat, {minutes} dakika, {seconds} saniye")
        print(f"Ortalama analiz süresi: {avg_time:.2f} saniye")
