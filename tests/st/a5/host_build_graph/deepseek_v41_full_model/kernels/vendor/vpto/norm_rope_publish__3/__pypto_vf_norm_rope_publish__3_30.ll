; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat>, <128 x bfloat>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_norm_rope_publish__3_30(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 22912
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %40, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %41

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %7, i32 1)
  br label %10

10:                                               ; preds = %37, %6
  %11 = phi i16 [ %38, %37 ], [ 0, %6 ]
  %12 = icmp slt i16 %11, 7
  br i1 %12, label %13, label %39

13:                                               ; preds = %10
  %14 = sext i16 %11 to i64
  %15 = mul i64 %14, 512
  br label %16

16:                                               ; preds = %19, %13
  %17 = phi i16 [ %36, %19 ], [ 0, %13 ]
  %18 = icmp slt i16 %17, 4
  br i1 %18, label %19, label %37

19:                                               ; preds = %16
  %20 = sext i16 %17 to i64
  %21 = mul i64 %20, 128
  %22 = add i64 %15, %21
  %23 = mul i64 %22, 2
  %24 = getelementptr i8, ptr addrspace(6) %2, i64 %23
  %25 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %24, i32 0, i32 0, i32 0)
  %26 = add i64 %22, 64
  %27 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat> %9, <128 x bfloat> %25)
  %28 = extractvalue { <128 x bfloat>, <128 x bfloat> } %27, 0
  %29 = extractvalue { <128 x bfloat>, <128 x bfloat> } %27, 1
  %30 = bitcast <128 x bfloat> %28 to <64 x float>
  %31 = mul i64 %22, 4
  %32 = getelementptr i8, ptr addrspace(6) %0, i64 %31
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %30, ptr addrspace(6) %32, i32 0, i32 2, i32 0, <256 x i1> %8)
  %33 = bitcast <128 x bfloat> %29 to <64 x float>
  %34 = mul i64 %26, 4
  %35 = getelementptr i8, ptr addrspace(6) %0, i64 %34
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %33, ptr addrspace(6) %35, i32 0, i32 2, i32 0, <256 x i1> %8)
  %36 = add i16 %17, 1
  br label %16

37:                                               ; preds = %16
  %38 = add i16 %11, 1
  br label %10

39:                                               ; preds = %10
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %39
  %40 = add i64 %4, 1
  br label %3, !llvm.loop !1

41:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
