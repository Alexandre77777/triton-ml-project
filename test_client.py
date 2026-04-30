"""Стресс-тест API"""

try: import requests
except ImportError: import subprocess, sys; subprocess.check_call([sys.executable, "-m", "pip", "install", "requests"]); import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL = "http://localhost:8080"

# Тестовые данные
VALID_INSTANCE = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984, "AveBedrms": 1.024,
    "Population": 322.0, "AveOccup": 2.556, "Latitude": 37.88, "Longitude": -122.23
}

INVALID_NEGATIVE = {**VALID_INSTANCE, "MedInc": -5.0}
INVALID_MISSING = {"MedInc": 5.0}

# ═══════════════════════════════════════════════════════════════
# Вспомогательные функции
# ═══════════════════════════════════════════════════════════════

def request(method, url, **kwargs):
    """Выполняет запрос и возвращает (статус, время_мс)."""
    start = time.perf_counter()
    try:
        resp = requests.request(method, url, timeout=60, **kwargs)
        return resp.status_code, (time.perf_counter() - start) * 1000
    except Exception as e:
        return 0, str(e)


def print_result(name, status, time_ms, expected=200):
    """Выводит результат теста."""
    ok = "✅" if status == expected else "❌"
    time_str = f"{time_ms:.1f} мс" if isinstance(time_ms, float) else time_ms
    print(f"{ok} {name:<45} | Статус: {status:<3} | Время: {time_str}")


def concurrent_requests(url, payload, count):
    """Выполняет count параллельных запросов."""
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = [executor.submit(request, "POST", url, json=payload) for _ in range(count)]
        return [f.result() for f in as_completed(futures)]


# ═══════════════════════════════════════════════════════════════
# Тесты
# ═══════════════════════════════════════════════════════════════

def run_tests():
    print("=" * 80)
    print("🧪 СТРЕСС-ТЕСТИРОВАНИЕ API")
    print("=" * 80)
    
    # ─────────── Базовые тесты ───────────
    print("\n📋 БАЗОВЫЕ ТЕСТЫ")
    print("-" * 80)
    
    status, ms = request("GET", f"{API_URL}/health")
    print_result("Health check", status, ms)
    
    status, ms = request("GET", f"{API_URL}/")
    print_result("Root endpoint", status, ms)
    
    status, ms = request("POST", f"{API_URL}/predict", json={"instances": VALID_INSTANCE})
    print_result("Predict (1 объект)", status, ms)
    
    status, ms = request("POST", f"{API_URL}/predict", json={"instances": [VALID_INSTANCE] * 5})
    print_result("Predict (5 объектов)", status, ms)
    
    # ─────────── Негативные тесты ───────────
    print("\n📋 НЕГАТИВНЫЕ ТЕСТЫ")
    print("-" * 80)
    
    status, ms = request("POST", f"{API_URL}/predict", json={})
    print_result("Пустой запрос", status, ms, expected=422)
    
    status, ms = request("POST", f"{API_URL}/predict", json={"instances": INVALID_NEGATIVE})
    print_result("Отрицательный MedInc", status, ms, expected=422)
    
    status, ms = request("POST", f"{API_URL}/predict", json={"instances": INVALID_MISSING})
    print_result("Недостающие поля", status, ms, expected=422)
    
    status, ms = request("GET", f"{API_URL}/nonexistent")
    print_result("Несуществующий эндпоинт", status, ms, expected=404)
    
    # ─────────── Нагрузочные тесты (большие батчи) ───────────
    print("\n📋 НАГРУЗОЧНЫЕ ТЕСТЫ (БОЛЬШИЕ БАТЧИ)")
    print("-" * 80)
    
    for count in [100, 500, 1000, 5000]:
        status, ms = request("POST", f"{API_URL}/predict", json={"instances": [VALID_INSTANCE] * count})
        print_result(f"Predict ({count} объектов)", status, ms)
    
    # ─────────── Стресс-тесты (параллельные запросы) ───────────
    print("\n📋 СТРЕСС-ТЕСТЫ (ПАРАЛЛЕЛЬНЫЕ ЗАПРОСЫ)")
    print("-" * 80)
    
    for concurrent in [10, 50, 100, 200]:
        start = time.perf_counter()
        results = concurrent_requests(f"{API_URL}/predict", {"instances": VALID_INSTANCE}, concurrent)
        total_ms = (time.perf_counter() - start) * 1000
        
        success = sum(1 for s, _ in results if s == 200)
        times = [ms for _, ms in results if isinstance(ms, float)]
        avg_ms = sum(times) / len(times) if times else 0
        
        ok = "✅" if success == concurrent else "⚠️"
        print(f"{ok} {concurrent} параллельных запросов              | Успешно: {success}/{concurrent:<3} | Общее: {total_ms:>6.0f} мс | Среднее: {avg_ms:.1f} мс")
    
    # ─────────── Экстремальный тест ───────────
    print("\n📋 ЭКСТРЕМАЛЬНЫЙ ТЕСТ")
    print("-" * 80)
    
    start = time.perf_counter()
    results = concurrent_requests(f"{API_URL}/predict", {"instances": [VALID_INSTANCE] * 100}, 50)
    total_ms = (time.perf_counter() - start) * 1000
    
    success = sum(1 for s, _ in results if s == 200)
    print(f"{'✅' if success == 50 else '⚠️'} 50 запросов × 100 объектов (5000 инференсов) | Успешно: {success}/50 | Время: {total_ms:.0f} мс")
    
    # ─────────── Итог ───────────
    print("\n" + "=" * 80)
    print("✅ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()