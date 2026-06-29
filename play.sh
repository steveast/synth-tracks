#!/usr/bin/env bash
# synth-tracks — фоновое «радио»: бесконечная, разнообразная музыка под работу.
#
# Каждый трек рендерится с новым сидом (поэтому не повторяется); следующий
# готовится в фоне, пока играет текущий, — почти без пауз и без долгого
# ожидания на старте.
#
# Использование:  ./play.sh [стиль] [минут_всего] [минут_на_трек]
#   стиль         : focus | dub | trance | ambient    (по умолчанию dub)
#   минут_всего   : сколько играть суммарно            (по умолчанию 60)
#   минут_на_трек : длина одного трека                 (по умолчанию 8)
#
# Примеры:
#   ./play.sh                 # dub, 1 час, треки по 8 мин
#   ./play.sh focus           # lo-fi, 1 час
#   ./play.sh dub 120 10      # dub, 2 часа, треки по 10 мин
#
# Стоп — Ctrl-C.

cd "$(dirname "$0")" || exit 1

style="${1:-dub}"
total="${2:-60}"
track="${3:-8}"

gen="${style}_gen.py"
if [ ! -f "$gen" ]; then
  echo "Нет генератора '$gen'. Доступные стили: focus dub trance ambient" >&2
  exit 1
fi

PY="./.venv/bin/python"
[ -x "$PY" ] || PY="python3"
command -v mpv >/dev/null || { echo "Для воспроизведения нужен mpv." >&2; exit 1; }

tmp="$(mktemp -d)"
cleanup() { pkill -P $$ 2>/dev/null; rm -rf "$tmp"; exit 0; }
trap cleanup INT TERM

render() {  # render <seed> <outfile>
  if [ "$style" = "trance" ]; then        # у trance_gen нет --minutes
    "$PY" "$gen" --seed "$1" --out "$2" >/dev/null 2>&1
  else
    "$PY" "$gen" --minutes "$track" --seed "$1" --out "$2" >/dev/null 2>&1
  fi
}

end=$(( $(date +%s) + total * 60 ))
s=$RANDOM
cur="$tmp/$s.wav"
echo "♪ Рендерю первый трек ($style)…"
render "$s" "$cur"

while [ "$(date +%s)" -lt "$end" ]; do
  ns=$(( s + 1 )); nxt="$tmp/$ns.wav"
  render "$ns" "$nxt" &                    # следующий готовится в фоне
  echo "♪ Играю $style (сид $s).  Стоп — Ctrl-C."
  mpv --no-video --really-quiet "$cur"
  wait 2>/dev/null                         # дождаться рендера следующего
  rm -f "$cur"
  cur="$nxt"; s="$ns"
done

echo "Готово — отыграл $total мин."
cleanup
