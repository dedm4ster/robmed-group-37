#!/usr/bin/env python3
"""Desliga e verifica o torque dos motores Dynamixel selecionados.

Exemplos:
    python torque_off.py
    python torque_off.py --port /dev/ttyUSB0
    python torque_off.py --port COM5 --ids 1 2 3 4

Desligar o torque não corta a alimentação; o braço pode ceder sob gravidade.
"""

from __future__ import annotations

import argparse
import os
import sys

from dxl_bus import ADDR, DynamixelBus


DEFAULT_PORT = "COM4" if os.name == "nt" else "/dev/ttyACM0"
DEFAULT_BAUD = 1_000_000
DEFAULT_IDS = (1, 2, 3, 4)


def _motor_ids(values: list[int]) -> list[int]:
    if not values:
        raise argparse.ArgumentTypeError("indica pelo menos um ID de motor")
    if any(dxl_id < 1 or dxl_id > 252 for dxl_id in values):
        raise argparse.ArgumentTypeError("os IDs têm de estar entre 1 e 252")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("não repitas IDs")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=DEFAULT_PORT, help=f"porta serial (default: {DEFAULT_PORT})")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"baud rate (default: {DEFAULT_BAUD})")
    parser.add_argument(
        "--ids",
        nargs="+",
        type=int,
        default=list(DEFAULT_IDS),
        metavar="ID",
        help="IDs a desligar (default: 1 2 3 4)",
    )
    args = parser.parse_args(argv)

    try:
        ids = _motor_ids(args.ids)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if args.baud <= 0:
        parser.error("--baud tem de ser positivo")

    bus = DynamixelBus(args.port, baud=args.baud)
    failures = 0
    opened = False
    try:
        bus.open()
        opened = True
        print(f"Barramento ligado: {args.port} @ {args.baud}")

        for dxl_id in ids:
            try:
                bus.ping(dxl_id)
            except Exception as exc:
                print(f"ID {dxl_id}: sem resposta ({exc})")
                failures += 1
                continue

            watchdog_tripped = False
            try:
                watchdog = bus.read(
                    dxl_id,
                    ADDR["BUS_WATCHDOG"],
                    1,
                    signed=False,
                )
                watchdog_tripped = watchdog == 255
                if watchdog_tripped:
                    bus.clear_bus_watchdog(dxl_id)
            except Exception as exc:
                # Ainda tenta torque-off mesmo que o watchdog não possa ser lido.
                print(f"ID {dxl_id}: aviso ao ler/limpar watchdog: {exc}")

            try:
                bus.torque(dxl_id, False)
                if watchdog_tripped:
                    # Recupera um valor seguro de 1 s em vez de deixar o
                    # watchdog desativado após a limpeza do estado tripado.
                    bus.set_bus_watchdog(dxl_id, 1000)
                torque = bus.read(
                    dxl_id,
                    ADDR["TORQUE_ENABLE"],
                    1,
                    signed=False,
                )
                if torque == 0:
                    print(f"ID {dxl_id}: torque OFF confirmado")
                else:
                    print(f"ID {dxl_id}: ERRO — torque continua ON ({torque})")
                    failures += 1
            except Exception as exc:
                print(f"ID {dxl_id}: ERRO ao desligar/verificar torque: {exc}")
                failures += 1
    except Exception as exc:
        print(f"Falha ao abrir o barramento: {exc}", file=sys.stderr)
        failures += 1
    finally:
        if opened:
            try:
                bus.close()
            except Exception as exc:
                print(f"Aviso ao fechar o barramento: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
