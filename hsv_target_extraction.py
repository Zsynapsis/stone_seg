import cv2
import numpy as np
from matplotlib import pyplot as plt
import os
from pathlib import Path
import sys
from sklearn.cluster import KMeans

try:
    from PIL import Image
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORT = True
except ImportError:
    HEIC_SUPPORT = False
    print("警告: 未安装pillow-heif，无法处理HEIC格式。")
    print("安装方法: pip install pillow-heif")


plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False               # Ensure minus sign displays correctly

class RockSegmentation:
    """
    石头白色区域自适应分割系统
    功能：
    1. 自适应前景（石头）分割，适应光照变化
    2. 局部白色区域提取
    """
    
    def __init__(self):
        self.original_img = None
        self.foreground_mask = None
        self.white_regions_mask = None
        self.converted_path = None  # 保存转换后的路径
    
    def convert_heic_to_jpg(self, heic_path, output_dir=None, quality=95):
        """
        将HEIC格式转换为JPG
        
        参数:
            heic_path: HEIC文件路径
            output_dir: 输出目录，默认与原文件同目录
            quality: JPG质量 (1-100)
        
        返回:
            jpg_path: 转换后的JPG路径
        """
        if not HEIC_SUPPORT:
            raise ImportError("请安装pillow-heif: pip install pillow-heif")
        
        heic_path = Path(heic_path)
        
        if output_dir is None:
            output_dir = heic_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成输出路径
        jpg_filename = heic_path.stem + '_converted.jpg'
        jpg_path = output_dir / jpg_filename
        
        print(f"转换HEIC -> JPG: {heic_path.name} -> {jpg_filename}")
        
        try:
            # 使用PIL读取HEIC
            img = Image.open(heic_path)
            
            # 转换为RGB（如果是RGBA）
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 保存为JPG
            img.save(jpg_path, 'JPEG', quality=quality, optimize=True)
            print(f"转换成功: {jpg_path}")
            
            return str(jpg_path)
            
        except Exception as e:
            raise RuntimeError(f"HEIC转换失败: {e}")
    
    def auto_convert_image(self, image_path, output_dir=None):
        """
        自动检测并转换图像格式
        支持: HEIC, HEIF, JPG, JPEG, PNG, BMP, TIFF等
        
        参数:
            image_path: 输入图像路径
            output_dir: 输出目录（用于HEIC转换）
        
        返回:
            processed_path: 处理后的图像路径（JPG格式）
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"文件不存在: {image_path}")
        
        # 获取文件扩展名
        ext = image_path.suffix.lower()
        
        # HEIC/HEIF需要转换
        if ext in ['.heic', '.heif']:
            print(f"检测到HEIC格式: {image_path.name}")
            converted_path = self.convert_heic_to_jpg(image_path, output_dir)
            self.converted_path = converted_path
            return converted_path
        
        # 其他格式直接使用
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
            print(f"使用原始格式: {ext}")
            return str(image_path)
        
        else:
            # 尝试用PIL读取并转换
            print(f"未知格式 {ext}，尝试转换...")
            try:
                img = Image.open(image_path)
                
                if output_dir is None:
                    output_dir = image_path.parent
                else:
                    output_dir = Path(output_dir)
                    output_dir.mkdir(parents=True, exist_ok=True)
                
                jpg_path = output_dir / (image_path.stem + '_converted.jpg')
                
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img.save(jpg_path, 'JPEG', quality=95)
                
                print(f"转换成功: {jpg_path}")
                self.converted_path = str(jpg_path)
                return str(jpg_path)
                
            except Exception as e:
                raise RuntimeError(f"无法处理格式 {ext}: {e}")
        
    def load_image(self, image_path, auto_convert=True, output_dir=None):
        """
        加载图像，支持自动格式转换
        
        参数:
            image_path: 图像路径（支持HEIC, JPG, PNG等）
            auto_convert: 是否自动转换HEIC等格式
            output_dir: 转换后文件的输出目录
        """
        if auto_convert:
            # 自动检测并转换格式
            processed_path = self.auto_convert_image(image_path, output_dir)
        else:
            processed_path = image_path
        
        # 使用OpenCV读取图像
        self.original_img = cv2.imread(processed_path)
        
        if self.original_img is None:
            raise ValueError(f"无法加载图像: {processed_path}")
        
        print(f"图像加载成功: {self.original_img.shape}")
        return self.original_img

    def _fill_holes(self, binary_mask):
        """
        填充二值mask内部的孔洞（黑色区域）
        
        方法：使用泛洪填充从边缘开始填充背景，剩下的就是前景+内部孔洞
        
        参数:
            binary_mask: 二值mask (0或1)
        
        返回:
            filled_mask: 填充后的mask
        """
        # 方法: 使用泛洪填充（更准确）
        binary_mask = binary_mask.astype(np.uint8)
        h, w = binary_mask.shape
        
        # 创建稍大的mask用于泛洪填充
        mask_flood = np.zeros((h + 2, w + 2), np.uint8)
        
        # 复制原始mask
        filled = binary_mask.copy()
        
        # 从四个角开始泛洪填充背景（假设角落都是背景）
        cv2.floodFill(filled, mask_flood, (0, 0), 1)
        
        # 反转：现在1是前景+孔洞，0是背景
        filled = 1 - filled
        
        # 或运算：保留原始前景，同时填充孔洞
        filled = np.maximum(binary_mask, filled)
        
        return filled.astype(np.uint8)
    
    def segment_foreground_color(self, n_clusters=2, morph_kernel_size=7, debug=False):
        """
        基于颜色聚类的前景分割（适合石头这种颜色差异明显的情况）
        """
        img = self.original_img.copy()
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        h, w, _ = lab.shape
        lab_2d = lab.reshape((-1, 3))

        # Step 1: KMeans 聚类（颜色分群）
        kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
        labels = kmeans.fit_predict(lab_2d)
        centers = kmeans.cluster_centers_

        # Step 2: 判断哪个类是“石头”——选 L 值较低的那类
        rock_cluster = np.argmin(centers[:, 0])  # L 最小
        mask = (labels == rock_cluster).astype(np.uint8).reshape((h, w))

        # Step 3: 形态学操作清理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Step 4: 取最大连通区域（石头主体）
        num_labels, label_img, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (label_img == largest_label).astype(np.uint8)

        mask_filled = self._fill_holes(mask)
        self.foreground_mask = mask_filled

        if debug:
            overlay = img.copy()
            overlay[mask_filled.astype(bool)] = [0, 255, 0]  # 前景标绿
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.title("Original")
            plt.axis("off")
            plt.subplot(1, 2, 2)
            plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            plt.title("Segmented (Color KMeans)")
            plt.axis("off")
            # plt.show()
            plt.close()   # ✅ 每个debug可视化后关掉窗口

        return mask_filled

    def extract_white_regions(self, 
                             percentile_threshold=95,
                             min_region_size=50,
                             use_lab=True):
        """
        步骤2：在前景区域内提取相对白色的区域
        使用前景区域灰度统计的分位数作为全局阈值
        
        参数:
            percentile_threshold: 灰度百分位数阈值（0-100），默认95表示只保留前5%最亮的区域
            min_region_size: 最小区域像素数
            use_lab: 是否使用LAB色彩空间的L通道（亮度），False则使用灰度图
        """
        if self.foreground_mask is None:
            raise ValueError("请先运行 segment_foreground()")
        
        img = self.original_img.copy()
        
        # 获取亮度通道
        if use_lab:
            # 使用LAB色彩空间的L通道（感知亮度）
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            intensity = lab[:, :, 0]
        else:
            # 使用灰度图
            intensity = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 提取前景区域的所有灰度值
        foreground_pixels = intensity[self.foreground_mask > 0]
        
        if len(foreground_pixels) == 0:
            raise ValueError("前景区域为空，无法提取白色区域")
        
        # 计算前景区域灰度值的指定分位数作为阈值
        threshold_value = np.percentile(foreground_pixels, percentile_threshold)
        
        print(f"前景灰度统计: 最小={foreground_pixels.min()}, "
              f"最大={foreground_pixels.max()}, "
              f"均值={foreground_pixels.mean():.1f}, "
              f"{percentile_threshold}%分位数={threshold_value:.1f}")
        
        # 在前景区域内应用阈值分割
        white_mask = np.zeros_like(intensity, dtype=np.uint8)
        white_mask[(intensity >= threshold_value) & (self.foreground_mask > 0)] = 1
        
        # 形态学操作，平滑结果并连接邻近区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        
        # 去除小的噪声区域
        white_mask = self._remove_small_regions(white_mask, min_region_size)
        
        # 统计结果
        white_pixels = np.sum(white_mask)
        total_fg_pixels = np.sum(self.foreground_mask)
        percentage = (white_pixels / total_fg_pixels * 100) if total_fg_pixels > 0 else 0
        
        print(f"白色区域统计: 像素数={white_pixels}, "
              f"占前景比例={percentage:.2f}%")
        
        self.white_regions_mask = white_mask

        return white_mask    

    def _remove_small_regions(self, mask, min_size):
        """移除小于指定大小的连通区域"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        result = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_size:
                result[labels == i] = 1
        
        return result
    
    def visualize_results(self, save_path=None):
        """可视化所有步骤的结果"""
        if self.original_img is None:
            raise ValueError("请先加载图像")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 原始图像
        axes[0, 0].imshow(cv2.cvtColor(self.original_img, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('src')
        axes[0, 0].axis('off')
        
        # 灰度图
        gray = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2GRAY)
        axes[0, 1].imshow(gray, cmap='gray')
        axes[0, 1].set_title('gray')
        axes[0, 1].axis('off')
        
        # LAB-L通道（亮度）
        lab = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2LAB)
        axes[0, 2].imshow(lab[:, :, 0], cmap='gray')
        axes[0, 2].set_title('LAB-L')
        axes[0, 2].axis('off')
        
        # 前景mask
        if self.foreground_mask is not None:
            axes[1, 0].imshow(self.foreground_mask, cmap='gray')
            axes[1, 0].set_title('foreground')
            axes[1, 0].axis('off')
        
        # 白色区域mask
        if self.white_regions_mask is not None:
            axes[1, 1].imshow(self.white_regions_mask, cmap='gray')
            axes[1, 1].set_title('white regions')
            axes[1, 1].axis('off')
        
        # 叠加结果
        if self.white_regions_mask is not None:
            overlay = self.original_img.copy()
            # 绿色标记白色区域
            overlay[self.white_regions_mask > 0] = [0, 255, 0]
            result = cv2.addWeighted(self.original_img, 0.6, overlay, 0.4, 0)
            axes[1, 2].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            axes[1, 2].set_title('overlay')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")

        plt.close(fig)   # ✅ 释放matplotlib窗口资源
        
    def process_pipeline(self, image_path,
                        percentile=95,
                        min_size=50,
                        auto_convert=True,
                        output_dir=None):
        """
        完整处理流程
        
        参数:
            image_path: 图像路径（支持HEIC, JPG, PNG等）
            local_window: 局部窗口大小
            percentile: 亮度百分位数阈值
            min_size: 最小区域大小
            auto_convert: 是否自动转换HEIC等格式
            output_dir: 转换文件的输出目录
        
        返回:
            white_regions_mask: 白色区域掩码
        """
        print(f"加载图像: {image_path}")
        self.load_image(image_path, auto_convert=auto_convert, output_dir=output_dir)
        
        print(f"步骤1: 前景分割")
        # self.segment_foreground(morph_kernel_size=15, save_prefix='E:\\A_code_class\\py\\600\\batch_result')
        self.segment_foreground_color(morph_kernel_size=20, debug=False)
        

        print(f"步骤2: 白色区域提取 (阈值: {percentile}%分位数)")
        self.extract_white_regions(
            percentile_threshold=percentile,
            min_region_size=min_size
        )
        return self.white_regions_mask

    def export_white_region_stats(self, image_name, output_dir):
        """
        导出白色区域的统计信息：
        每一行包括：
        - 白色区域id
        - 连通区域像素数
        - 连通区域像素占目标区域比例
        并在末尾输出：
        - 白色区域总像素及总占比
        - 目标区域像素数与周长
        """
        import pandas as pd

        if self.white_regions_mask is None or self.foreground_mask is None:
            raise ValueError("请先运行 extract_white_regions()")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        target_mask = self.foreground_mask.astype(np.uint8)
        white_mask = self.white_regions_mask.astype(np.uint8)
        target_area = int(np.sum(target_mask))

        # ===== 计算目标区域的周长 =====
        contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            target_perimeter = sum(cv2.arcLength(cnt, closed=True) for cnt in contours)
        else:
            target_perimeter = 0.0
        # =============================

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)

        data = []
        white_total = 0
        for i in range(1, num_labels):  # 跳过背景
            area = int(stats[i, cv2.CC_STAT_AREA])
            ratio = area / target_area if target_area > 0 else 0
            white_total += area
            data.append((i, area, ratio))

        data.sort(key=lambda x: x[1])

        df = pd.DataFrame(data, columns=["white_region_id", "pixel_count", "pixel_ratio"])

        # 添加汇总信息
        df.loc[len(df)] = ["--SUM--", white_total, white_total / target_area if target_area > 0 else 0]
        df.loc[len(df)] = ["--TARGET_AREA--", target_area, 1.0]
        df.loc[len(df)] = ["--TARGET_PERIMETER--", target_perimeter, "pixels"]

        csv_path = output_dir / f"{image_name}_areas.csv"
        df.to_csv(csv_path, index=False)
        print(f"📊 已输出统计表: {csv_path}")
        print(f"📏 目标区域周长: {target_perimeter:.2f} 像素")


def batch_process_images(input_dir, output_dir='./batch_result', percentile=95, min_size=50):
    """
    批量处理指定目录下的所有图像文件（包括 HEIC、JPG、PNG 等）
    并将结果保存到指定输出目录。

    参数:
        input_dir (str): 输入图像目录
        output_dir (str): 输出结果保存目录
        percentile (int): 白色区域分位数阈值
        min_size (int): 最小区域大小
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_exts = {'.heic', '.heif', '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [p for p in input_dir.iterdir() if p.suffix.lower() in valid_exts]

    if not image_files:
        print(f"未找到图像文件: {input_dir}")
        return

    print(f"共检测到 {len(image_files)} 张图像，开始批量处理...")

    segmenter = RockSegmentation()
    for i, img_path in enumerate(image_files, 1):
        try:
            print(f"\n[{i}/{len(image_files)}] 处理: {img_path.name}")

            segmenter.process_pipeline(
                image_path=str(img_path),
                percentile=percentile,
                min_size=min_size,
                auto_convert=True,
                output_dir=None  
            )
            result_name = img_path.stem + '_result.png'
            save_path = output_dir / result_name
            segmenter.visualize_results(save_path=str(save_path))
            segmenter.export_white_region_stats(img_path.stem, output_dir)


        except Exception as e:
            print(f"处理失败: {img_path.name} - {e}")

    print(f"\n✅ 批处理完成！结果已保存到: {output_dir}")


if __name__ == "__main__":

    print("=" * 50)
    print("正在处理图像或目录...")
    print("=" * 50)

    # 目标目录或者是单帧图像路径 e.g. "/data/zzz/black_particles_segmentation/RAP/15mm/image.heic" 或者 "/data/zzz/black_particles_segmentation/RAP/15mm"
    default_input = "test.jpg"   #E:\\A_code_class\\py\\600\\RAP\\test\\
    default_output = "./batch_result"

    percent = 90

    input_path = Path(default_input)
    output_dir = Path(default_output)

    if input_path.is_dir():
        print(f"检测到目录: {input_path}")
        batch_process_images(
            input_dir=str(input_path),
            output_dir=str(output_dir),
            percentile=percent
        )
       
    elif input_path.is_file():
        print(f"检测到单张图像: {input_path.name}")
        segmenter = RockSegmentation()
        mask = segmenter.process_pipeline(
            image_path=str(input_path),
            auto_convert=True,
            percentile=percent,
            output_dir=None
        )
        segmenter.visualize_results(save_path=str(output_dir / f"{input_path.stem}_result.png"))
        segmenter.export_white_region_stats(input_path.stem, output_dir)
        print(f"\n✅ 单张图像处理完成！结果已保存到: {output_dir}")

    else:
        print(f"❌ 无效路径: {input_path}")
