; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_merge_reg_0(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 81920
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 8192
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 24576
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %32, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %33

9:                                                ; preds = %6
  %10 = sext i32 %1 to i64
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  br label %15

15:                                               ; preds = %18, %9
  %16 = phi i64 [ %30, %18 ], [ 0, %9 ]
  %17 = icmp slt i64 %16, %10
  br i1 %17, label %18, label %31

18:                                               ; preds = %15
  %19 = mul i64 %16, 64
  %20 = mul i64 %19, 2
  %21 = getelementptr i8, ptr addrspace(6) %3, i64 %20
  %22 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %21, i32 0, i32 0, i32 0)
  %23 = mul i64 %19, 4
  %24 = getelementptr i8, ptr addrspace(6) %4, i64 %23
  %25 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %24, i32 0, i32 0, i32 0)
  %26 = mul i64 %19, 2
  %27 = getelementptr i8, ptr addrspace(6) %0, i64 %26
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %22, ptr addrspace(6) %27, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vld.vst()
  %28 = mul i64 %19, 4
  %29 = getelementptr i8, ptr addrspace(6) %5, i64 %28
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %25, ptr addrspace(6) %29, i32 0, i32 2, i32 0, <256 x i1> %14)
  call void @llvm.hivm.mem.bar.vv.all()
  %30 = add i64 %16, 1
  br label %15

31:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %31
  %32 = add i64 %7, 1
  br label %6, !llvm.loop !1

33:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
