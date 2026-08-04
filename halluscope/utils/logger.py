#!/usr/bin/env python3
"""
统一日志系统 - Unified Logging System

为整个MH数据处理pipeline提供统一的日志配置和管理。

功能：
1. 多级别日志（DEBUG, INFO, WARNING, ERROR, CRITICAL）
2. 同时输出到控制台和文件
3. Pipeline级别的执行追踪和报告生成
4. 阶段性日志分离（每个处理步骤独立日志文件）
5. 样本级别的成功/失败追踪
6. 自动生成JSON和Markdown格式报告

作者：WK, Antigravity
日期：2026-01-23
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass, asdict
from enum import Enum


# ============================================================================
# 枚举和数据类
# ============================================================================

class StepStatus(Enum):
    """步骤执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepLog:
    """单个步骤的日志记录"""
    step_name: str
    step_number: int
    status: StepStatus
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_seconds: Optional[float] = None
    input_path: Optional[str] = None
    output_dir: Optional[str] = None
    input_samples: Optional[int] = None
    output_samples: Optional[int] = None
    error_message: Optional[str] = None
    warnings: List[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict:
        """转换为字典"""
        data = asdict(self)
        data['status'] = self.status.value
        return data


# ============================================================================
# 日志配置常量
# ============================================================================

# 日志级别映射
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL
}

# 默认日志格式
DEFAULT_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
SIMPLE_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'

# 日志文件大小限制（10MB）
MAX_LOG_SIZE = 10 * 1024 * 1024
BACKUP_COUNT = 5  # 保留5个备份文件


# ============================================================================
# Pipeline级别日志器（用于端到端执行）
# ============================================================================

class PipelineLogger:
    """Pipeline统一日志管理器 - 用于端到端pipeline执行追踪"""

    def __init__(self, log_dir: str, pipeline_name: str = "data_pipeline"):
        """
        初始化Pipeline Logger

        Args:
            log_dir: 日志目录
            pipeline_name: Pipeline名称
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.pipeline_name = pipeline_name
        self.start_time = None
        self.end_time = None

        # 步骤日志
        self.steps: Dict[int, StepLog] = {}

        # 全局错误和警告
        self.global_errors: List[str] = []
        self.global_warnings: List[str] = []

        # 配置文件日志
        self._setup_file_logger()

    def _setup_file_logger(self):
        """配置文件日志记录器"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"pipeline_{timestamp}.log"

        # 创建logger
        self.logger = logging.getLogger(f"pipeline_{timestamp}")
        self.logger.setLevel(logging.INFO)

        # 清除已有handlers
        self.logger.handlers.clear()

        # 文件handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # 控制台handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # 格式化
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        self.log_file_path = log_file

    def start_pipeline(self, config: Optional[Dict] = None):
        """开始Pipeline"""
        self.start_time = datetime.now().isoformat()
        self.logger.info("=" * 80)
        self.logger.info(f"Pipeline Started: {self.pipeline_name}")
        self.logger.info(f"Start Time: {self.start_time}")
        self.logger.info("=" * 80)

        if config:
            self.logger.info("Pipeline Configuration:")
            self.logger.info(json.dumps(config, indent=2, ensure_ascii=False))

    def end_pipeline(self, status: str = "success"):
        """结束Pipeline"""
        self.end_time = datetime.now().isoformat()

        # 计算总时长
        if self.start_time:
            start_dt = datetime.fromisoformat(self.start_time)
            end_dt = datetime.fromisoformat(self.end_time)
            duration = (end_dt - start_dt).total_seconds()
        else:
            duration = 0

        self.logger.info("=" * 80)
        self.logger.info(f"Pipeline Ended: {self.pipeline_name}")
        self.logger.info(f"End Time: {self.end_time}")
        self.logger.info(f"Total Duration: {duration:.2f} seconds")
        self.logger.info(f"Status: {status}")
        self.logger.info("=" * 80)

        # 保存完整的执行报告
        self.save_report()

    def start_step(
        self,
        step_number: int,
        step_name: str,
        input_path: Optional[str] = None,
        output_dir: Optional[str] = None
    ):
        """开始一个步骤"""
        step_log = StepLog(
            step_name=step_name,
            step_number=step_number,
            status=StepStatus.RUNNING,
            start_time=datetime.now().isoformat(),
            input_path=input_path,
            output_dir=output_dir
        )

        self.steps[step_number] = step_log

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info(f"Step {step_number}: {step_name} - STARTED")
        self.logger.info(f"Input: {input_path}")
        self.logger.info(f"Output: {output_dir}")
        self.logger.info("=" * 80)

    def end_step(
        self,
        step_number: int,
        status: StepStatus = StepStatus.SUCCESS,
        input_samples: Optional[int] = None,
        output_samples: Optional[int] = None,
        error_message: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """结束一个步骤"""
        if step_number not in self.steps:
            self.logger.warning(f"Step {step_number} not found in logs")
            return

        step_log = self.steps[step_number]
        step_log.status = status
        step_log.end_time = datetime.now().isoformat()
        step_log.input_samples = input_samples
        step_log.output_samples = output_samples
        step_log.error_message = error_message

        if metadata:
            step_log.metadata.update(metadata)

        # 计算时长
        if step_log.start_time:
            start_dt = datetime.fromisoformat(step_log.start_time)
            end_dt = datetime.fromisoformat(step_log.end_time)
            step_log.duration_seconds = (end_dt - start_dt).total_seconds()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info(f"Step {step_number}: {step_log.step_name} - {status.value.upper()}")
        if input_samples is not None:
            self.logger.info(f"Input Samples: {input_samples}")
        if output_samples is not None:
            self.logger.info(f"Output Samples: {output_samples}")
            if input_samples and input_samples > 0:
                retention_rate = output_samples / input_samples * 100
                self.logger.info(f"Retention Rate: {retention_rate:.2f}%")
        if step_log.duration_seconds:
            self.logger.info(f"Duration: {step_log.duration_seconds:.2f} seconds")
        if error_message:
            self.logger.error(f"Error: {error_message}")
        self.logger.info("=" * 80)

    def add_step_warning(self, step_number: int, warning: str):
        """添加步骤警告"""
        if step_number in self.steps:
            self.steps[step_number].warnings.append(warning)
        self.logger.warning(f"[Step {step_number}] {warning}")

    def add_global_error(self, error: str):
        """添加全局错误"""
        self.global_errors.append(error)
        self.logger.error(f"[GLOBAL] {error}")

    def add_global_warning(self, warning: str):
        """添加全局警告"""
        self.global_warnings.append(warning)
        self.logger.warning(f"[GLOBAL] {warning}")

    def save_report(self):
        """保存完整的执行报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON格式报告
        report = {
            "pipeline_name": self.pipeline_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "steps": {k: v.to_dict() for k, v in self.steps.items()},
            "global_errors": self.global_errors,
            "global_warnings": self.global_warnings,
        }

        json_path = self.log_dir / f"pipeline_report_{timestamp}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        self.logger.info(f"Pipeline report saved to: {json_path}")

        # Markdown格式报告
        self._save_markdown_report(timestamp)

    def _save_markdown_report(self, timestamp: str):
        """保存Markdown格式报告"""
        md_path = self.log_dir / f"pipeline_report_{timestamp}.md"

        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# Pipeline Execution Report: {self.pipeline_name}\n\n")
            f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # 总览
            f.write("## Overview\n\n")
            f.write(f"- **Start Time**: {self.start_time}\n")
            f.write(f"- **End Time**: {self.end_time}\n")

            if self.start_time and self.end_time:
                start_dt = datetime.fromisoformat(self.start_time)
                end_dt = datetime.fromisoformat(self.end_time)
                duration = (end_dt - start_dt).total_seconds()
                f.write(f"- **Total Duration**: {duration:.2f} seconds\n")

            f.write(f"- **Total Steps**: {len(self.steps)}\n")

            # 步骤统计
            success_count = sum(1 for s in self.steps.values() if s.status == StepStatus.SUCCESS)
            failed_count = sum(1 for s in self.steps.values() if s.status == StepStatus.FAILED)

            f.write(f"- **Successful Steps**: {success_count}\n")
            f.write(f"- **Failed Steps**: {failed_count}\n\n")

            # 步骤详情
            f.write("## Step Details\n\n")

            for step_num in sorted(self.steps.keys()):
                step = self.steps[step_num]
                status_emoji = "✅" if step.status == StepStatus.SUCCESS else "❌"

                f.write(f"### {status_emoji} Step {step_num}: {step.step_name}\n\n")
                f.write(f"- **Status**: {step.status.value}\n")
                f.write(f"- **Duration**: {step.duration_seconds:.2f}s\n" if step.duration_seconds else "")
                f.write(f"- **Input**: `{step.input_path}`\n" if step.input_path else "")
                f.write(f"- **Output**: `{step.output_dir}`\n" if step.output_dir else "")

                if step.input_samples is not None:
                    f.write(f"- **Input Samples**: {step.input_samples:,}\n")
                if step.output_samples is not None:
                    f.write(f"- **Output Samples**: {step.output_samples:,}\n")
                    if step.input_samples and step.input_samples > 0:
                        retention = step.output_samples / step.input_samples * 100
                        f.write(f"- **Retention Rate**: {retention:.2f}%\n")

                if step.error_message:
                    f.write(f"- **Error**: {step.error_message}\n")

                if step.warnings:
                    f.write(f"- **Warnings**: {len(step.warnings)}\n")
                    for warning in step.warnings:
                        f.write(f"  - {warning}\n")

                if step.metadata:
                    f.write("- **Metadata**:\n")
                    for key, value in step.metadata.items():
                        f.write(f"  - {key}: {value}\n")

                f.write("\n")

            # 全局错误和警告
            if self.global_errors:
                f.write("## Global Errors\n\n")
                for error in self.global_errors:
                    f.write(f"- ❌ {error}\n")
                f.write("\n")

            if self.global_warnings:
                f.write("## Global Warnings\n\n")
                for warning in self.global_warnings:
                    f.write(f"- ⚠️ {warning}\n")
                f.write("\n")

        self.logger.info(f"Markdown report saved to: {md_path}")

    def get_summary(self) -> Dict[str, Any]:
        """获取执行摘要"""
        return {
            "pipeline_name": self.pipeline_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_steps": len(self.steps),
            "successful_steps": sum(1 for s in self.steps.values() if s.status == StepStatus.SUCCESS),
            "failed_steps": sum(1 for s in self.steps.values() if s.status == StepStatus.FAILED),
            "total_errors": len(self.global_errors),
            "total_warnings": len(self.global_warnings),
        }


# ============================================================================
# 阶段性日志记录器（用于单个步骤的详细追踪）
# ============================================================================

class StageLogger:
    """
    阶段性日志记录器

    为数据处理pipeline的每个阶段提供独立的日志和统计功能。
    适用于单个步骤内部的详细样本级别追踪。
    """

    def __init__(
        self,
        stage_name: str,
        log_dir: str = "./logs",
        enable_statistics: bool = True,
        file_logging: bool = True
    ):
        self.stage_name = stage_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.file_logging = file_logging

        self.logger = self._create_stage_logger()

        self.enable_statistics = enable_statistics
        self.statistics = {
            "stage": stage_name,
            "start_time": None,
            "end_time": None,
            "duration_seconds": 0,
            "total_processed": 0,
            "total_success": 0,
            "total_failed": 0,
            "error_details": []
        }

        self.failed_samples = []

    def _create_stage_logger(self):
        logger = logging.getLogger(self.stage_name)
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(SIMPLE_FORMAT)
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        if self.file_logging:
            log_path = self.log_dir / f"{self.stage_name}.log"
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=MAX_LOG_SIZE,
                backupCount=BACKUP_COUNT,
                encoding='utf-8'
            )
            file_handler.setLevel(logging.DEBUG)
            file_formatter = logging.Formatter(DEFAULT_FORMAT)
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)

        return logger

    def start(self):
        """开始阶段处理"""
        self.statistics["start_time"] = datetime.now().isoformat()
        self.logger.info(f"=" * 60)
        self.logger.info(f"开始阶段: {self.stage_name}")
        self.logger.info(f"=" * 60)

    def end(self):
        """结束阶段处理"""
        self.statistics["end_time"] = datetime.now().isoformat()

        # 计算duration
        if self.statistics["start_time"]:
            start = datetime.fromisoformat(self.statistics["start_time"])
            end = datetime.fromisoformat(self.statistics["end_time"])
            self.statistics["duration_seconds"] = (end - start).total_seconds()

        self.logger.info(f"=" * 60)
        self.logger.info(f"结束阶段: {self.stage_name}")
        self.logger.info(f"处理时间: {self.statistics['duration_seconds']:.2f} 秒")
        self.logger.info(f"=" * 60)

        # 保存统计信息
        if self.enable_statistics:
            self._save_statistics()

    def log_sample_success(self, sample_id: str, message: str = ""):
        """记录样本处理成功"""
        self.statistics["total_processed"] += 1
        self.statistics["total_success"] += 1
        if message:
            self.logger.debug(f"[SUCCESS] Sample {sample_id}: {message}")

    def log_sample_failure(
        self,
        sample_id: str,
        error: str,
        error_type: str = "unknown",
        details: Optional[Dict] = None
    ):
        """
        记录样本处理失败

        Args:
            sample_id: 样本ID
            error: 错误信息
            error_type: 错误类型（如 "cot_generation", "hallucination_injection"）
            details: 额外的详细信息
        """
        self.statistics["total_processed"] += 1
        self.statistics["total_failed"] += 1

        # 记录到日志
        self.logger.warning(f"[FAILED] Sample {sample_id} ({error_type}): {error}")

        # 记录到失败样本列表
        failed_record = {
            "sample_id": sample_id,
            "error_type": error_type,
            "error": error,
            "timestamp": datetime.now().isoformat()
        }

        if details:
            failed_record.update(details)

        self.failed_samples.append(failed_record)

    def log_error(self, error_type: str, message: str, traceback: Optional[str] = None):
        """记录错误详情"""
        error_record = {
            "error_type": error_type,
            "message": message,
            "timestamp": datetime.now().isoformat()
        }

        if traceback:
            error_record["traceback"] = traceback

        self.statistics["error_details"].append(error_record)
        self.logger.error(f"[{error_type}] {message}")

        if traceback:
            self.logger.debug(f"Traceback:\n{traceback}")

    def log_progress(self, current: int, total: int, prefix: str = "处理进度"):
        """记录处理进度"""
        percentage = (current / total * 100) if total > 0 else 0
        self.logger.info(f"{prefix}: {current}/{total} ({percentage:.1f}%)")

    def update_statistics(self, key: str, value: Any):
        """更新统计信息"""
        self.statistics[key] = value

    def increment_statistic(self, key: str, increment: int = 1):
        """增加统计计数"""
        if key not in self.statistics:
            self.statistics[key] = 0
        self.statistics[key] += increment

    def debug(self, message: str):
        """DEBUG级别日志"""
        self.logger.debug(message)

    def info(self, message: str):
        """INFO级别日志"""
        self.logger.info(message)

    def warning(self, message: str):
        """WARNING级别日志"""
        self.logger.warning(message)

    def error(self, message: str):
        """ERROR级别日志"""
        self.logger.error(message)

    def critical(self, message: str):
        """CRITICAL级别日志"""
        self.logger.critical(message)

    def exception(self, message: str):
        """记录异常信息（包含traceback）"""
        self.logger.exception(message)

    def _save_statistics(self):
        if not self.file_logging:
            return
        stats_file = self.log_dir / f"{self.stage_name}_statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=2)
        self.logger.info(f"统计信息已保存: {stats_file}")

        if self.failed_samples:
            failed_file = self.log_dir / f"{self.stage_name}_failed_samples.json"
            with open(failed_file, 'w', encoding='utf-8') as f:
                json.dump(self.failed_samples, f, ensure_ascii=False, indent=2)
            self.logger.info(f"失败样本详情已保存: {failed_file} (共 {len(self.failed_samples)} 条)")

    def print_summary(self):
        """打印统计摘要"""
        print("\n" + "=" * 60)
        print(f"{self.stage_name} - 处理摘要")
        print("=" * 60)
        print(f"总处理样本数: {self.statistics['total_processed']}")
        print(f"成功样本数: {self.statistics['total_success']}")
        print(f"失败样本数: {self.statistics['total_failed']}")

        if self.statistics['total_processed'] > 0:
            success_rate = self.statistics['total_success'] / self.statistics['total_processed'] * 100
            print(f"成功率: {success_rate:.2f}%")

        print(f"处理时间: {self.statistics['duration_seconds']:.2f} 秒")
        print("=" * 60 + "\n")


# ============================================================================
# 便捷函数
# ============================================================================

def get_pipeline_logger(
    log_dir: str = "./logs",
    pipeline_name: str = "data_pipeline"
) -> PipelineLogger:
    """
    获取Pipeline日志器（用于端到端执行）

    Args:
        log_dir: 日志目录
        pipeline_name: Pipeline名称

    Returns:
        PipelineLogger实例
    """
    return PipelineLogger(log_dir=log_dir, pipeline_name=pipeline_name)


def get_stage_logger(
    stage_name: str,
    log_dir: str = "./logs"
) -> StageLogger:
    """
    获取阶段日志器（用于单个步骤）

    Args:
        stage_name: 阶段名称
        log_dir: 日志目录

    Returns:
        StageLogger实例
    """
    return StageLogger(stage_name=stage_name, log_dir=log_dir)


# ============================================================================
# 向后兼容性导出
# ============================================================================

# 导出主要类和函数供外部使用
__all__ = [
    'PipelineLogger',
    'StageLogger',
    'StepStatus',
    'StepLog',
    'get_pipeline_logger',
    'get_stage_logger',
]
