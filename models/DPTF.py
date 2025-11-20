import torch
import torch.nn as nn
from layers.Autoformer_EncDec import series_decomp

class FFTBranch(nn.Module):
    def __init__(self,configs):
        super(FFTBranch, self).__init__()
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.dropout = configs.dropout
        self.proj = nn.Sequential(
            nn.Linear(self.seq_len//2 + 1, self.seq_len),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.seq_len, self.seq_len)
        )
        self.out_proj = nn.Conv1d(self.enc_in, self.c_out, kernel_size=1)

    def forward(self, x):
        """
        x: [B, C, L] (B=batch, C=channel/feature, L=seq_len)
        """
        X_f = torch.fft.rfft(x, dim=-1) 
        X_f = torch.abs(X_f)  
        X_f = self.proj(X_f)  # [B, C, L]
        out = self.out_proj(X_f)
        return out


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # get parameters
        self.configs = configs
        self.seq_len = configs.seq_len                
        self.pred_len = configs.pred_len              
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.period_len = configs.period_len          
        self.downsample_len = configs.downsample_len  


        trend_activation = configs.trend_activation
        dropout = configs.dropout

        # Decomposition Kernel Size
        kernel_size = 25
        self.decompsition = series_decomp(kernel_size)
        self.fft_branch = FFTBranch(configs)
        self.alpha = nn.Parameter(torch.tensor(0.5))

        self.seg_num_x = []
        self.seg_num_y = []

        self.avg = nn.ModuleList()              
        self.trend_linear = nn.ModuleList()     
        self.upsample_linear = nn.ModuleList()  

        if trend_activation == 'Identity':
            self.activation = nn.Identity()
        elif trend_activation == 'gelu':
            self.activation = nn.GELU()


        for period in self.period_len:
            self.seg_num_x.append(self.seq_len // period)
            if self.pred_len % period!=0:
                self.seg_num_y.append((self.pred_len // period)+1)
            else:
                self.seg_num_y.append(self.pred_len // period)

            self.trend_linear.append(nn.ModuleList())
            self.upsample_linear.append(nn.ModuleList())

        for i in range(len(self.period_len)): 
            self.trend_linear[i].append(
                nn.Sequential(
                    nn.Linear(self.seg_num_x[i], 2 * self.seg_num_x[i], bias=False),
                    self.activation,
                    nn.Dropout(dropout),
                    nn.Linear(2 * self.seg_num_x[i], self.seg_num_y[i],bias=False)
                )
            )
        
        for i in range(len(self.downsample_len)):

            self.avg.append(nn.AvgPool1d(kernel_size=self.downsample_len[i], stride = self.downsample_len[i]))   #添加平均池化层

            
            for j in range(len(self.period_len)):  
                self.trend_linear[j].append(nn.Sequential(
                        nn.Linear(self.seg_num_x[j], 2 * self.seg_num_x[j], bias=False),
                        self.activation,
                        nn.Dropout(dropout),
                        nn.Linear(2 * self.seg_num_x[j], self.seg_num_y[j],bias=False))
                )
                if i == 0:
                    self.upsample_linear[j].append(nn.Sequential(
                        nn.Linear(self.period_len[j]//self.downsample_len[i], self.period_len[j], bias=False),
                        self.activation,
                        nn.Dropout(dropout),
                        nn.Linear(self.period_len[j], self.period_len[j], bias=False)))
                else:
                    self.upsample_linear[j].append(nn.Sequential(
                        nn.Linear(self.period_len[j] // self.downsample_len[i], self.period_len[j] // self.downsample_len[i-1], bias=False),
                        self.activation,
                        nn.Dropout(dropout),
                        nn.Linear(self.period_len[j] // self.downsample_len[i - 1], self.period_len[j] // self.downsample_len[i - 1], bias=False)
                    ))
    def forward(self, x):
        
        batch_size = x.shape[0]
        
        # normalization and permute     b,s,c -> b,c,s
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)

        # decompostion
        x1, x2 = self.decompsition(x)       # x1: seasonal x2: trend

        y = [ [] for _ in self.period_len]
        z = [ [] for _ in self.period_len]
  
        for i, period in enumerate(self.period_len):
            y[i].append(x2.reshape(-1, self.seg_num_x[i], self.period_len[i]).permute(0, 2, 1))
            z[i].append(x1.reshape(-1, self.seg_num_x[i], self.period_len[i]).permute(0, 2, 1))

        for i in range(len(self.downsample_len)):
            a = self.avg[i](x2) 
            b = self.avg[i](x1)
            for j in range(len(self.period_len)):
                y[j].append(a.reshape(-1, self.seg_num_x[j], self.period_len[j]//self.downsample_len[i]).permute(0, 2, 1))
                z[j].append(b.reshape(-1, self.seg_num_x[j], self.period_len[j]//self.downsample_len[i]).permute(0, 2, 1))
                
                
        # downsampling: b,c,s -> bc,n,w -> bc,w,n 

        # sparse forecasting
        for i in range(len(self.period_len)):
            for j in range(len(self.downsample_len)+1):
                y[i][j] = (self.trend_linear[i][j](y[i][j])).permute(0, 2, 1)
                z[i][j] = (self.trend_linear[i][j](z[i][j])).permute(0, 2, 1)

        for i in range(len(self.period_len)):
            for j in range(len(self.downsample_len), 0, -1):
                
                y[i][j] = self.upsample_linear[i][j-1](y[i][j])
                y[i][j-1] = (y[i][j-1] + y[i][j])/2                        

                z[i][j] = self.upsample_linear[i][j-1](z[i][j])
                z[i][j-1] = (z[i][j-1] + z[i][j])/2
            
            if self.pred_len % self.period_len[i] != 0: 
                y[i][0] = y[i][0].reshape(batch_size, self.enc_in, -1)
                y[i][0] = y[i][0][:, :, :self.pred_len]
                z[i][0] = z[i][0].reshape(batch_size, self.enc_in, -1)
                z[i][0] = z[i][0][:, :, :self.pred_len]
            else:  
                y[i][0] = y[i][0].reshape(batch_size, self.enc_in, self.pred_len)
                z[i][0] = z[i][0].reshape(batch_size, self.enc_in, self.pred_len)
 
        trend = sum(y[i][0] for i in range(len(self.period_len))) / len(self.period_len)

        trend = trend.permute(0, 2, 1)  # b,c,s -> b,s,c

        # seasonal = (z[0][0] + z[1][0])/len(self.period_len)
        seasonal = sum(z[i][0] for i in range(len(self.period_len))) / len(self.period_len)
        seasonal = seasonal.permute(0, 2, 1)

        z_time = trend  + seasonal + seq_mean

        # Frequency Branch
        z_freq = self.fft_branch(x)  # [B,C,L] -> [B,C,L]
        z_freq = z_freq[:, :, :self.pred_len].permute(0, 2, 1) + seq_mean

        out = self.alpha * z_time + (1 - self.alpha) * z_freq



        return out
