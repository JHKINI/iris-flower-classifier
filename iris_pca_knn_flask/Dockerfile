# syntax=docker/dockerfile:1
FROM python:3.14-slim

# 파이썬 출력 버퍼링 끄고, .pyc 캐시 생성 방지
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 의존성 먼저 설치 (레이어 캐시 활용)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 소스 + 모델 복사
COPY app.py .
COPY templates/ templates/
COPY static/ static/
COPY img/ img/
COPY model/ model/

# non-root 사용자로 실행
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 5003

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5003/').status==200 else 1)"

# 프로덕션 WSGI 서버(gunicorn)로 기동. app.py의 app.run(debug=True)는 로컬 실행용이며
# 컨테이너에서는 사용하지 않는다.
CMD ["gunicorn", "--bind", "0.0.0.0:5003", "--workers", "2", "--threads", "2", "--timeout", "60", "app:app"]
