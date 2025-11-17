# Copyright (c) OpenMMLab. All rights reserved.
import logging

try:
    from mmcv.utils import get_logger
except ImportError:
    import logging
    def get_logger(name, log_file=None, log_level=logging.INFO):
        """Get logger."""
        logger = logging.getLogger(name)
        logger.setLevel(log_level)
        # 确保不重复添加handler
        if not logger.handlers:
            # 添加StreamHandler（输出到控制台）
            stream_handler = logging.StreamHandler()
            stream_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            stream_handler.setFormatter(stream_formatter)
            logger.addHandler(stream_handler)
            
            # 如果指定了log_file，添加FileHandler（输出到文件）
            if log_file:
                file_handler = logging.FileHandler(log_file)
                file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
                file_handler.setFormatter(file_formatter)
                logger.addHandler(file_handler)
        return logger


def get_root_logger(log_file=None, log_level=logging.INFO):
    """Get the root logger.

    The logger will be initialized if it has not been initialized. By default a
    StreamHandler will be added. If `log_file` is specified, a FileHandler will
    also be added. The name of the root logger is the top-level package name,
    e.g., "mmseg".

    Args:
        log_file (str | None): The log filename. If specified, a FileHandler
            will be added to the root logger.
        log_level (int): The root logger level. Note that only the process of
            rank 0 is affected, while other processes will set the level to
            "Error" and be silent most of the time.

    Returns:
        logging.Logger: The root logger.
    """

    logger = get_logger(name='mmseg', log_file=log_file, log_level=log_level)

    return logger
