; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__select_short_history_24(ptr addrspace(6) %0, i64 %1, i16 %2) #0 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 17152
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %29, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %30

9:                                                ; preds = %6
  %10 = getelementptr i16, ptr addrspace(6) %5, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %11 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %12 = mul i64 %1, 2
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %14

14:                                               ; preds = %18, %9
  %15 = phi i64 [ %27, %18 ], [ 0, %9 ]
  %16 = phi <32 x i8> [ %26, %18 ], [ %11, %9 ]
  %17 = icmp slt i64 %15, %12
  br i1 %17, label %18, label %28

18:                                               ; preds = %14
  %19 = mul i64 %15, 128
  %20 = getelementptr i16, ptr addrspace(6) %4, i64 %19
  %21 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %20, i32 0, i32 0, i32 0)
  %22 = getelementptr i16, ptr addrspace(6) %0, i64 %19
  %23 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %22, i32 0, i32 0, i32 0)
  %24 = call <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16> %21, i16 %2, <256 x i1> %13)
  %25 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %23, <256 x i1> %24, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %26 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %25, ptr addrspace(6) %10, <32 x i8> %16, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %27 = add i64 %15, 1
  br label %14

28:                                               ; preds = %14
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %16, ptr addrspace(6) %10, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %28
  %29 = add i64 %7, 1
  br label %6, !llvm.loop !1

30:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
