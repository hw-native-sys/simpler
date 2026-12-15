; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_proj_q_a_5_aiv_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 528
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %25, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %26

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %10

10:                                               ; preds = %13, %7
  %11 = phi i64 [ %23, %13 ], [ 0, %7 ]
  %12 = icmp slt i64 %11, %1
  br i1 %12, label %13, label %24

13:                                               ; preds = %10
  %14 = mul i64 %11, 64
  %15 = mul i64 %14, 2
  %16 = getelementptr i8, ptr addrspace(6) %0, i64 %15
  %17 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %16, i32 0, i32 14, i32 0)
  %18 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %17, <256 x i1> %9, i32 0)
  %19 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %18, <64 x float> %18, <256 x i1> %8)
  %20 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %19, <256 x i1> %8)
  %21 = mul i64 %11, 4
  %22 = getelementptr i8, ptr addrspace(6) %3, i64 %21
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %20, ptr addrspace(6) %22, i32 0, i32 5, i32 0, <256 x i1> undef)
  call void @llvm.hivm.mem.bar.vv.all()
  %23 = add i64 %11, 1
  br label %10

24:                                               ; preds = %10
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %24
  %25 = add i64 %5, 1
  br label %4, !llvm.loop !1

26:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
