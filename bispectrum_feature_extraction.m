clear
clc

FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ=1.014*10^3;%sample frequncey around 1kHz
EEG_data_AD=readmatrix('C:\Users\yoavz\OneDrive\Desktop\final project\Alzhimer Dieasese Research\E12_sick_4months_no_headers');

N=ceil(((length(EEG_data_AD)*10^(-3))/6)-1);
Time=EEG_data_AD(:,1);%time = N samples
ARRAY=ceil(length(EEG_data_AD)/N)-1;

%Segmentation AD data
EEG_1_SA_B_AD=zeros(ARRAY,N);%ch1 - Blue 
for i = 1:N
    
    %EEG_1_SA_B_AD(:,1)=EEG_data_AD(1:ARRAY,2);%ch1 - Blue
    EEG_1_SA_B_AD(:,i)=EEG_data_AD((ARRAY)*(i):(ARRAY)*(i),2);%ch1 - Blue
end

%Filtering EEG to Alpha & Beta wavelength & cleaning overall noise from
%measurements 

fpass_alpha=8;%8hz
fstop_alpha=12;%12hz

fpass_beta=13;%13hz
fstop_beta=30;%30hz

fpass_EEG_Spectrum=0.1;%0.1hz
fstop_EEG_Spectrum=100;%100hz
Alpha_EEG_1_SA_B_AD=zeros(ARRAY,N);
Beta_EEG_1_SA_B_AD=zeros(ARRAY,N);
EEG1_spec_AD=zeros(ARRAY,N);
for i = 1:N
Alpha_EEG_1_SA_B_AD(:,i)=bandpass(EEG_1_SA_B_AD(:,i),[fpass_alpha fstop_alpha],FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ);%alpha band

Beta_EEG_1_SA_B_AD(:,i)=bandpass(EEG_1_SA_B_AD(:,i),[fpass_beta fstop_beta],FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ);%beta band

EEG1_spec_AD(:,i)=bandpass(EEG_1_SA_B_AD(:,i),[fpass_EEG_Spectrum fstop_EEG_Spectrum],FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ);%0.1-100hz
end

outx_freq=0:FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ/(length(Time)/N):FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ-FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ/(length(Time)./N);%frequncy array
time_array_6_sec=0:1/FOUR_CHANNEL_TETHERED_RAT_SYSTEM_Sample_FREQ:5.9964;

Features=zeros(N,200);
for j=1:N-149
%Bspectrum function call
Input_for_bisp=EEG1_spec_AD(:,j);
[bisp,freq,cum,lag]=bisp3cum(Input_for_bisp,outx_freq,3,'hamming','unbiased');


%Feature extraction section
Phase_bisp=angle(bisp)*180/pi
abs_bisp=abs(bisp)
Diag_phase=diag(Phase_bisp);
Diag_mag=diag(abs_bisp);
Diag_bisp=diag(bisp);
SVD_phase=svds(Phase_bisp);
SVD_mag=svds(abs_bisp);
SVD_bisp=svds(bisp);
%Statistics
magntitude_min=min(abs_bisp);
magntitude_max=max(abs_bisp);
magntitude_mean=mean(abs_bisp);
magntitude_var=var(abs_bisp);
magntitude_std=std(abs_bisp);
magntitude_skewness=skewness(abs_bisp);
magntitude_kurtosis=kurtosis(abs_bisp);

Phase_min=min(Phase_bisp);
Phase_max=max(Phase_bisp);
Phase_mean=mean(Phase_bisp);
Phase_var=var(Phase_bisp);
Phase_std=std(Phase_bisp);
Phase_skewness=skewness(Phase_bisp);
Phase_kurtosis=kurtosis(Phase_bisp);

Features_bisp=[Diag_phase',Diag_mag',SVD_phase',SVD_mag',SVD_bisp',magntitude_min,magntitude_max,magntitude_mean,magntitude_var,magntitude_std,magntitude_skewness,magntitude_kurtosis,Phase_min,Phase_max,Phase_mean,Phase_var,Phase_std,Phase_skewness,Phase_kurtosis];


end
