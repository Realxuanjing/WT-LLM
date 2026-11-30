% MATLAB脚本用于创建和自定义图表
% 由Python生成，支持进一步自定义

%% 可配置参数 - 修改这些参数以自定义图表 %%

% 图表尺寸和字体
figWidth = 800;              % 图表宽度（像素）
figHeight = 600;             % 图表高度（像素）
axesFontSize = 12;           % 坐标轴字体大小
titleFontSize = 16;          % 标题字体大小
labelFontSize = 14;          % 坐标轴标签字体大小
legendFontSize = 12;         % 图例字体大小
legendLocation = 'best';     % 图例位置: 'best', 'northeast', 'northwest', 等

% 线条样式和标记
lineWidth = 2;               % 线条宽度
markerSize = 8;              % 标记大小
perfectCSILineStyle = '--';  % Perfect CSI线型: '-', '--', ':', '-.'
modelLineStyle = '-';        % 模型线型: '-', '--', ':', '-.'

% 标记类型 - 为每个模型定义不同的标记
markerStyles = {'o', 's', 'd', '^', 'v', '>', '<', 'p', 'h', '*'};

% 颜色方案 - 手动定义比默认颜色更鲜明的颜色
% 可以修改这些颜色以匹配您的喜好
customColors = [
    0.0000, 0.4470, 0.7410;  % 蓝色
    0.8500, 0.3250, 0.0980;  % 橙色
    0.4660, 0.6740, 0.1880;  % 绿色
    0.9350, 0.1780, 0.2840;  % 红色
    0.4940, 0.1840, 0.5560;  % 紫色
    0.3010, 0.7450, 0.9330;  % 青色
    0.6350, 0.0780, 0.1840;  % 棕红色
    0.0000, 0.0000, 0.0000;  % 黑色
    0.7500, 0.7500, 0.0000;  % 黄色
    0.2500, 0.2500, 0.2500;  % 灰色
];

% Perfect CSI特殊设置
perfectCSIColor = [0, 0, 0];  % 黑色
perfectCSIMarker = 's';       % 方形标记
perfectCSILineWidth = 2;      % 线宽

% 网格和背景设置
gridAlpha = 0.3;             % 网格线透明度
gridStyle = '--';            % 网格线样式
backgroundColor = 'white';   % 背景颜色

% 图表导出设置
saveFigure = true;           % 是否保存图表
outputFormat = 'fig';        % 输出格式: 'fig', 'png', 'eps', 'pdf'
figureResolution = 300;      % 解析度 (dpi)

%% 加载数据 %%
load('nmse_vs_frame_vel50_snr10.mat');

%% 创建图表 %%
fig = figure('Position', [100, 100, figWidth, figHeight], 'Color', backgroundColor);
hold on;

% 调试信息
disp('变量信息:');
who

% 跟踪图例条目
plot_handles = [];
legend_entries = {};

%% 绘制数据 %%
if exist('labels', 'var') && exist('x_values', 'var')
    % 确保labels是cell数组
    if ~iscell(labels)
        labels_cell = cell(length(labels), 1);
        for i = 1:length(labels)
            if ischar(labels(i))
                labels_cell{i} = labels(i,:);
            else
                labels_cell{i} = ['Line ', num2str(i)];
            end
        end
        labels = labels_cell;
    end

    % 打印标签以进行调试
    disp('标签内容:');
    for i = 1:length(labels)
        disp(labels{i});
    end

    % 绘制每条线
    for i = 0:length(labels)-1
        varname = ['y_values_', num2str(i)];
        if exist(varname, 'var')
            data = eval(varname);
            if length(data) <= length(x_values)
                % 检查是否是Perfect CSI线
                is_perfect_csi = false;
                if iscell(labels) && i+1 <= length(labels)
                    label_text = labels{i+1};
                    if ischar(label_text) && strcmp(label_text, 'Perfect CSI')
                        is_perfect_csi = true;
                    end
                end

                if is_perfect_csi
                    h = plot(x_values(1:length(data)), data, ...
                        [perfectCSILineStyle, perfectCSIMarker], ...
                        'LineWidth', perfectCSILineWidth, ...
                        'MarkerSize', markerSize, ...
                        'Color', perfectCSIColor);
                    plot_handles = [plot_handles, h];
                    legend_entries{end+1} = 'Perfect CSI';
                else
                    % 计算颜色和标记索引（确保在界限内）
                    colorIdx = mod(i, size(customColors, 1)) + 1;
                    markerIdx = mod(i, length(markerStyles)) + 1;
                    
                    % 获取标签文本
                    if iscell(labels) && i+1 <= length(labels)
                        label_text = labels{i+1};
                    else
                        label_text = ['Line ', num2str(i+1)];
                    end
                    
                    % 绘制带有自定义样式的线
                    h = plot(x_values(1:length(data)), data, ...
                        [modelLineStyle, markerStyles{markerIdx}], ...
                        'LineWidth', lineWidth, ...
                        'MarkerSize', markerSize, ...
                        'Color', customColors(colorIdx,:));
                    plot_handles = [plot_handles, h];
                    legend_entries{end+1} = label_text;
                end
            else
                warning(['Data length for ', varname, ' exceeds x_values length']);
            end
        end
    end
end

%% 添加标签和调整样式 %%
% 添加X轴标签
if exist('x_label', 'var')
    if ischar(x_label) || iscellstr(x_label)
        xlabel(x_label, 'FontSize', labelFontSize);
    end
end

% 添加Y轴标签
if exist('y_label', 'var')
    if ischar(y_label) || iscellstr(y_label)
        ylabel(y_label, 'FontSize', labelFontSize);
    end
end

% 添加标题
if exist('title_text', 'var')
    try
        if ischar(title_text) || iscellstr(title_text)
            title_str = title_text;
            if iscellstr(title_text) && ~isempty(title_text)
                title_str = title_text{1};
            end
            title(title_str, 'FontSize', titleFontSize);
        else
            disp('标题不是字符串或单元格数组，跳过');
        end
    catch err
        disp(['设置标题时出错: ', err.message]);
    end
end

% 创建图例
if ~isempty(plot_handles) && ~isempty(legend_entries)
    try
        lgd = legend(plot_handles, legend_entries);
        set(lgd, 'FontSize', legendFontSize, 'Location', legendLocation);
    catch err
        disp(['创建图例时出错: ', err.message]);
    end
end

% 添加网格
grid on;
set(gca, 'GridAlpha', gridAlpha, 'GridLineStyle', gridStyle);
box on;
hold off;

%% 调整图表大小和边距 %%
ax = gca;
ax.FontSize = axesFontSize;
set(gcf, 'Position', [100, 100, figWidth, figHeight]);
set(gca, 'LooseInset', get(gca, 'TightInset'));

%% 保存图表 %%
if saveFigure
    figFileName = 'nmse_vs_frame_vel50_snr10';
    try
        saveas(gcf, [figFileName, '.', outputFormat]);
        disp(['图表已保存为: ', figFileName, '.', outputFormat]);
        
        % 如果需要，可以同时保存为其他格式
        % print(gcf, figFileName, '-dpng', ['-r', num2str(figureResolution)]);
        % print(gcf, figFileName, '-depsc');
        % print(gcf, figFileName, '-dpdf');
    catch err
        disp(['保存图表时出错: ', err.message]);
    end
end

%% 完成 %%
disp('图表创建完成！');
